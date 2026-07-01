use crate::{AnalyzeOptions, DetectorConfig, FrameAnalyzer, SCuiseiError, XvidDetectorConfig};
use const_str::cstr;
use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::slice;
use std::sync::Mutex;
use thiserror::Error;
use vapoursynth4_rs::{
    ColorFamily, SampleType, VideoInfo,
    core::CoreRef,
    declare_plugin,
    frame::{Frame, FrameContext, VideoFrame},
    key,
    map::{AppendMode, Key, MapRef, Value},
    node::{
        ActivationReason, Dependencies, Filter, FilterDependency, FilterMode, Node, RequestPattern,
        VideoNode,
    },
    utils::is_constant_video_format,
};

const FRAME_GROUP_SIZE: i32 = 20;

#[derive(Debug, Error)]
pub enum VapourSynthError {
    #[error("{0}")]
    SCuisei(#[from] SCuiseiError),
    #[error("clip must have constant YUV420P8 format")]
    UnsupportedFormat,
    #[error("invalid frame property name '{0}'")]
    InvalidPropName(String),
    #[error("internal state lock is poisoned")]
    PoisonedLock,
    #[error("frame index {0} is out of range")]
    FrameOutOfRange(i32),
}

impl AsRef<CStr> for VapourSynthError {
    fn as_ref(&self) -> &CStr {
        let message = format!("scuisei: {self}");
        let c_message = CString::new(message).expect("error message should not contain NUL bytes");
        Box::leak(c_message.into_boxed_c_str())
    }
}

struct SceneDetectState {
    analyzer: FrameAnalyzer,
    last_frame: i32,
    decisions: Vec<bool>,
}

pub(crate) struct SceneDetectFilter {
    node: VideoNode,
    prop_key: Key,
    state: Mutex<SceneDetectState>,
}

fn options_from_input(input: MapRef<'_>) -> AnalyzeOptions {
    AnalyzeOptions {
        input: PathBuf::new(),
        native_res: input.get_int(key!(c"native_res"), 0).unwrap_or(0) != 0,
        hwdec: None,
        dump_scores: false,
        xvid_config: XvidDetectorConfig {
            search_radius: input
                .get_int_saturated(key!(c"me_search_radius"), 0)
                .unwrap_or(crate::cli::DEFAULT_ME_SEARCH_RADIUS),
            intra_thresh: input
                .get_int_saturated(key!(c"me_intra_thresh"), 0)
                .unwrap_or(crate::cli::DEFAULT_ME_INTRA_THRESH),
            intra_thresh2: input
                .get_float(key!(c"me_intra_thresh2"), 0)
                .unwrap_or(crate::cli::DEFAULT_ME_INTRA_THRESH2),
        },
        adaptive_config: DetectorConfig {
            window_size: input
                .get_int_saturated(key!(c"window_size"), 0)
                .ok()
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(crate::cli::DEFAULT_WINDOW_SIZE),
            sigma: input
                .get_float(key!(c"sigma"), 0)
                .unwrap_or(crate::cli::DEFAULT_SIGMA),
            base_threshold: input
                .get_float(key!(c"base_threshold"), 0)
                .unwrap_or(crate::cli::DEFAULT_BASE_THRESHOLD),
            min_hist_distance: input
                .get_float(key!(c"min_hist_distance"), 0)
                .unwrap_or(crate::cli::DEFAULT_MIN_HIST_DISTANCE),
            min_score: input
                .get_float(key!(c"min_score"), 0)
                .unwrap_or(crate::cli::DEFAULT_MIN_SCORE),
            sad_weight: input
                .get_float(key!(c"sad_weight"), 0)
                .unwrap_or(crate::cli::DEFAULT_SAD_WEIGHT),
            hist_weight: input
                .get_float(key!(c"hist_weight"), 0)
                .unwrap_or(crate::cli::DEFAULT_HIST_WEIGHT),
        },
        postprocess_config: crate::PostprocessConfig::default(),
    }
}

fn validate_format(vi: &VideoInfo) -> Result<(), VapourSynthError> {
    if !is_constant_video_format(vi) {
        return Err(VapourSynthError::UnsupportedFormat);
    }
    if vi.format.color_family != ColorFamily::YUV
        || vi.format.sample_type != SampleType::Integer
        || vi.format.bits_per_sample != 8
        || vi.format.sub_sampling_w != 1
        || vi.format.sub_sampling_h != 1
        || vi.format.num_planes != 3
    {
        return Err(VapourSynthError::UnsupportedFormat);
    }
    Ok(())
}

fn copy_luma(frame: &VideoFrame, luma: &mut Vec<u8>) -> Result<(usize, usize), VapourSynthError> {
    let width = usize::try_from(frame.frame_width(0))
        .map_err(|_| SCuiseiError::internal("negative frame width"))?;
    let height = usize::try_from(frame.frame_height(0))
        .map_err(|_| SCuiseiError::internal("negative frame height"))?;
    let stride = usize::try_from(frame.stride(0))
        .map_err(|_| SCuiseiError::internal("negative frame stride"))?;
    let src = frame.plane(0);

    luma.resize(
        width
            .checked_mul(height)
            .ok_or_else(|| SCuiseiError::internal("frame dimensions overflow"))?,
        0,
    );
    for row in 0..height {
        let src_row = unsafe { slice::from_raw_parts(src.add(row.saturating_mul(stride)), width) };
        let dst_start = row.saturating_mul(width);
        luma[dst_start..dst_start + width].copy_from_slice(src_row);
    }

    Ok((width, height))
}

impl SceneDetectFilter {
    fn request_missing_frames(
        n: i32,
        state: &SceneDetectState,
        mut ctx: FrameContext,
        node: &VideoNode,
    ) {
        if n > state.last_frame {
            let end_frame = state
                .last_frame
                .saturating_add((n - state.last_frame).min(FRAME_GROUP_SIZE));
            for frame in state.last_frame + 1..=end_frame {
                ctx.request_frame_filter(frame, node);
            }
        } else {
            ctx.request_frame_filter(n, node);
        }
    }

    fn process_missing_frames(
        &self,
        n: i32,
        state: &mut SceneDetectState,
        ctx: &mut FrameContext,
    ) -> Result<bool, VapourSynthError> {
        if n <= state.last_frame {
            return Ok(false);
        }

        let end_frame = state
            .last_frame
            .saturating_add((n - state.last_frame).min(FRAME_GROUP_SIZE));
        let mut luma = Vec::new();
        for frame_index in state.last_frame + 1..=end_frame {
            let src = self.node.get_frame_filter(frame_index, ctx);
            let (width, height) = copy_luma(&src, &mut luma)?;
            let decision = state.analyzer.push_luma_frame(&luma, width, height)?;
            let cache_index = usize::try_from(frame_index)
                .map_err(|_| VapourSynthError::FrameOutOfRange(frame_index))?;
            if cache_index >= state.decisions.len() {
                return Err(VapourSynthError::FrameOutOfRange(frame_index));
            }
            state.decisions[cache_index] = decision.is_cut;
            state.last_frame = frame_index;
        }

        Ok(n > state.last_frame)
    }
}

impl Filter for SceneDetectFilter {
    const FILTER_MODE: FilterMode = FilterMode::FrameState;

    type Error = VapourSynthError;
    type FrameType = VideoFrame;
    type FilterData = ();

    const NAME: &'static CStr = cstr!("SceneDetect");
    const ARGS: &'static CStr = cstr!(
        "clip:vnode;prop:data:opt;native_res:int:opt;window_size:int:opt;sigma:float:opt;base_threshold:float:opt;min_hist_distance:float:opt;min_score:float:opt;sad_weight:float:opt;hist_weight:float:opt;me_search_radius:int:opt;me_intra_thresh:int:opt;me_intra_thresh2:float:opt;"
    );
    const RETURN_TYPE: &'static CStr = cstr!("clip:vnode;");

    fn create(
        input: MapRef<'_>,
        output: MapRef<'_>,
        _data: Option<Box<Self::FilterData>>,
        mut core: CoreRef<'_>,
    ) -> Result<(), Self::Error> {
        let node = input.get_video_node(key!(c"clip"), 0).unwrap();
        let vi = node.info().clone();
        validate_format(&vi)?;

        let prop_name = input
            .get_utf8(key!(c"prop"), 0)
            .ok()
            .filter(|name| !name.is_empty())
            .unwrap_or("_SceneChangePrev");
        let prop_key = Key::new(prop_name)
            .map_err(|_| VapourSynthError::InvalidPropName(prop_name.to_string()))?;

        let options = options_from_input(input);
        let analyzer = FrameAnalyzer::new(&options)?;
        let num_frames = usize::try_from(vi.num_frames)
            .map_err(|_| SCuiseiError::internal("negative frame count"))?;
        let filter = Self {
            node: node.clone(),
            prop_key,
            state: Mutex::new(SceneDetectState {
                analyzer,
                last_frame: -1,
                decisions: vec![false; num_frames],
            }),
        };

        let deps = [FilterDependency {
            source: node.as_ptr(),
            request_pattern: RequestPattern::General,
        }];
        core.create_video_filter(
            output,
            cstr!("SceneDetect"),
            &vi,
            Box::new(filter),
            Dependencies::new(&deps).unwrap(),
        );

        Ok(())
    }

    fn get_frame(
        &self,
        n: i32,
        activation_reason: ActivationReason,
        _frame_data: *mut *mut c_void,
        mut ctx: FrameContext,
        core: CoreRef<'_>,
    ) -> Result<Option<VideoFrame>, Self::Error> {
        match activation_reason {
            ActivationReason::Initial => {
                let state = self
                    .state
                    .lock()
                    .map_err(|_| VapourSynthError::PoisonedLock)?;
                Self::request_missing_frames(n, &state, ctx, &self.node);
            }
            ActivationReason::AllFramesReady => {
                {
                    let mut state = self
                        .state
                        .lock()
                        .map_err(|_| VapourSynthError::PoisonedLock)?;
                    if self.process_missing_frames(n, &mut state, &mut ctx)? {
                        Self::request_missing_frames(n, &state, ctx, &self.node);
                        return Ok(None);
                    }
                }

                let src = self.node.get_frame_filter(n, &mut ctx);
                let mut dst = core.copy_frame(&src);
                if let Some(mut props) = dst.properties_mut() {
                    let state = self
                        .state
                        .lock()
                        .map_err(|_| VapourSynthError::PoisonedLock)?;
                    let cache_index =
                        usize::try_from(n).map_err(|_| VapourSynthError::FrameOutOfRange(n))?;
                    let is_cut = state
                        .decisions
                        .get(cache_index)
                        .copied()
                        .ok_or(VapourSynthError::FrameOutOfRange(n))?;
                    props
                        .set(
                            &self.prop_key,
                            Value::Int(i64::from(is_cut)),
                            AppendMode::Replace,
                        )
                        .ok();
                }
                return Ok(Some(dst));
            }
            ActivationReason::Error => {}
        }

        Ok(None)
    }
}

declare_plugin!(
    c"com.yuv420p10le.scuisei",
    c"scuisei",
    c"SCuisei scene detection",
    (0, 1),
    VAPOURSYNTH_API_VERSION,
    0,
    (SceneDetectFilter, None)
);
