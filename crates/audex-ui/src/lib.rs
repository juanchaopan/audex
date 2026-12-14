//! Win32, Direct2D, DirectWrite, and WIC UI adapter crate.
//!
//! Currently provides a deterministic WARP software offscreen Direct2D/DirectWrite
//! subtitle renderer encoded to PNG via WIC for headless CI component testing and
//! desktop smoke checks.

use audex_core::ports::{PortError, SubtitleRenderer};
use thiserror::Error;
use windows::Win32::Foundation::{HGLOBAL, RPC_E_CHANGED_MODE};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_RENDER_TARGET_USAGE_NONE,
    D2D1_ROUNDED_RECT, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory, ID2D1Factory,
    ID2D1RenderTarget,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWriteCreateFactory, IDWriteFactory,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatPng, GUID_WICPixelFormat32bppBGRA,
    GUID_WICPixelFormat32bppPBGRA, GUID_WICPixelFormat32bppRGBA, IWICImagingFactory,
    WICBitmapCacheOnLoad, WICBitmapDitherTypeNone, WICBitmapEncoderNoCache,
    WICBitmapPaletteTypeMedianCut, WICDecodeMetadataCacheOnLoad,
};
use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
    IStream, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
};
use windows::core::w;

/// Standard 8-byte PNG file signature.
pub const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

/// Maximum permitted offscreen render dimension in pixels.
pub const MAX_SURFACE_DIMENSION: u32 = 8192;

/// Errors returned by Direct2D/DirectWrite/WIC rendering routines.
#[derive(Debug, Error)]
pub enum UiError {
    /// Width or height was zero or exceeded [`MAX_SURFACE_DIMENSION`].
    #[error(
        "invalid render surface dimensions {width}x{height} (expected 1..={MAX_SURFACE_DIMENSION})"
    )]
    InvalidDimensions { width: u32, height: u32 },
    /// Underlying Windows COM / Direct2D / DirectWrite / WIC call failed.
    #[error("{context}: {source}")]
    Windows {
        context: &'static str,
        #[source]
        source: windows::core::Error,
    },
    /// Stream or decoded pixel buffer size could not be represented in memory.
    #[error("encoded PNG stream exceeded addressable buffer size")]
    StreamOverflow,
}

fn win_err(context: &'static str) -> impl FnOnce(windows::core::Error) -> UiError {
    move |source| UiError::Windows { context, source }
}

/// RAII guard balancing `CoInitializeEx` with `CoUninitialize` on the current thread.
struct ComGuard {
    should_uninitialize: bool,
}

impl ComGuard {
    fn init() -> Result<Self, UiError> {
        // SAFETY: `CoInitializeEx` is safe to call per thread with `None` reserved pointer.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr.is_ok() {
            Ok(Self {
                should_uninitialize: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            // COM is already initialized on this thread with a different apartment model;
            // we must not call CoUninitialize on drop.
            Ok(Self {
                should_uninitialize: false,
            })
        } else {
            Err(UiError::Windows {
                context: "CoInitializeEx",
                source: windows::core::Error::from(hr),
            })
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninitialize {
            // SAFETY: Matches a successful `CoInitializeEx` call on the same thread.
            unsafe { CoUninitialize() };
        }
    }
}

/// Renders a deterministic subtitle banner into an offscreen Direct2D software (WARP)
/// WIC bitmap and encodes it as PNG bytes using WIC.
pub fn render_subtitle_surface_png(
    text: &str,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UiError> {
    if width == 0 || height == 0 || width > MAX_SURFACE_DIMENSION || height > MAX_SURFACE_DIMENSION
    {
        return Err(UiError::InvalidDimensions { width, height });
    }

    let _com = ComGuard::init()?;

    // SAFETY: COM is initialized on this thread; `CLSID_WICImagingFactory` is an in-proc
    // system COM class implementing `IWICImagingFactory`.
    let wic_factory: IWICImagingFactory =
        unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
            .map_err(win_err("CoCreateInstance(CLSID_WICImagingFactory)"))?;

    // SAFETY: `wic_factory` is a valid COM interface pointer and dimensions were validated.
    let wic_bitmap = unsafe {
        wic_factory.CreateBitmap(
            width,
            height,
            &GUID_WICPixelFormat32bppPBGRA,
            WICBitmapCacheOnLoad,
        )
    }
    .map_err(win_err("IWICImagingFactory::CreateBitmap"))?;

    // SAFETY: `D2D1CreateFactory` creates a standalone single-threaded Direct2D factory.
    let d2d_factory: ID2D1Factory =
        unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
            .map_err(win_err("D2D1CreateFactory"))?;

    let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
        usage: D2D1_RENDER_TARGET_USAGE_NONE,
        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
    };

    // SAFETY: `wic_bitmap` uses `GUID_WICPixelFormat32bppPBGRA`, matching `rt_props`.
    let render_target =
        unsafe { d2d_factory.CreateWicBitmapRenderTarget(&wic_bitmap, &raw const rt_props) }
            .map_err(win_err("ID2D1Factory::CreateWicBitmapRenderTarget"))?;

    // Grayscale antialiasing avoids host ClearType subpixel variation across machines/CI.
    // SAFETY: `render_target` is a valid `ID2D1RenderTarget`.
    unsafe {
        render_target.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
    }

    draw_subtitle_banner(&render_target, text, width, height)?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width, height)
}

#[allow(clippy::cast_precision_loss)]
fn draw_subtitle_banner(
    render_target: &ID2D1RenderTarget,
    text: &str,
    width: u32,
    height: u32,
) -> Result<(), UiError> {
    // SAFETY: `DWriteCreateFactory` initializes a shared DirectWrite factory.
    let dwrite_factory: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
        .map_err(win_err("DWriteCreateFactory"))?;

    // SAFETY: `dwrite_factory` is valid and font family / locale strings are null-terminated UTF-16.
    let text_format = unsafe {
        dwrite_factory.CreateTextFormat(
            w!("Segoe UI"),
            None,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            24.0,
            w!("en-US"),
        )
    }
    .map_err(win_err("IDWriteFactory::CreateTextFormat"))?;

    // SAFETY: `text_format` is a valid `IDWriteTextFormat`.
    unsafe {
        text_format
            .SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)
            .map_err(win_err("IDWriteTextFormat::SetTextAlignment"))?;
        text_format
            .SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)
            .map_err(win_err("IDWriteTextFormat::SetParagraphAlignment"))?;
    }

    let bg_color = D2D1_COLOR_F {
        r: 0.07,
        g: 0.09,
        b: 0.13,
        a: 0.94,
    };
    let border_color = D2D1_COLOR_F {
        r: 0.30,
        g: 0.62,
        b: 0.98,
        a: 0.90,
    };
    let text_color = D2D1_COLOR_F {
        r: 0.96,
        g: 0.97,
        b: 0.99,
        a: 1.0,
    };

    // SAFETY: `render_target` is valid; color values are finite floats.
    let bg_brush = unsafe { render_target.CreateSolidColorBrush(&raw const bg_color, None) }
        .map_err(win_err("CreateSolidColorBrush(background)"))?;
    // SAFETY: `render_target` is valid; color values are finite floats.
    let border_brush =
        unsafe { render_target.CreateSolidColorBrush(&raw const border_color, None) }
            .map_err(win_err("CreateSolidColorBrush(border)"))?;
    // SAFETY: `render_target` is valid; color values are finite floats.
    let text_brush = unsafe { render_target.CreateSolidColorBrush(&raw const text_color, None) }
        .map_err(win_err("CreateSolidColorBrush(text)"))?;

    let w_f = width as f32;
    let h_f = height as f32;
    let inset = 4.0_f32.min(w_f / 4.0).min(h_f / 4.0);
    let panel_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: inset,
            top: inset,
            right: w_f - inset,
            bottom: h_f - inset,
        },
        radiusX: 12.0,
        radiusY: 12.0,
    };
    let text_rect = D2D_RECT_F {
        left: inset + 12.0,
        top: inset + 6.0,
        right: (w_f - inset - 12.0).max(inset + 12.0),
        bottom: (h_f - inset - 6.0).max(inset + 6.0),
    };
    let line_y = (h_f - inset - 10.0).max(inset + 2.0);
    let accent_bar = D2D_RECT_F {
        left: inset + 24.0,
        top: line_y,
        right: (w_f - inset - 24.0).max(inset + 24.0),
        bottom: line_y + 1.0,
    };
    let wide_text: Vec<u16> = text.encode_utf16().collect();
    let clear_color = D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    // SAFETY: All resources (`bg_brush`, `border_brush`, `text_brush`, `text_format`) belong
    // to `render_target` / `dwrite_factory` and stay alive across BeginDraw..EndDraw.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target.FillRoundedRectangle(&raw const panel_rect, &bg_brush);
        render_target.DrawRoundedRectangle(&raw const panel_rect, &border_brush, 2.0, None);
        render_target.FillRectangle(&raw const accent_bar, &border_brush);
        render_target.DrawText(
            &wide_text,
            &text_format,
            &raw const text_rect,
            &text_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
            DWRITE_MEASURING_MODE_NATURAL,
        );
        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
    }

    Ok(())
}

fn encode_wic_bitmap_as_png(
    wic_factory: &IWICImagingFactory,
    wic_bitmap: &windows::Win32::Graphics::Imaging::IWICBitmap,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UiError> {
    // SAFETY: Passing null `HGLOBAL` with `fdeleteonrelease = true` allocates a new
    // self-managed in-memory `IStream`.
    let stream: IStream = unsafe { CreateStreamOnHGlobal(HGLOBAL::default(), true) }
        .map_err(win_err("CreateStreamOnHGlobal"))?;

    // SAFETY: `wic_factory` is valid and `GUID_ContainerFormatPng` is a built-in WIC codec.
    let encoder = unsafe { wic_factory.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null()) }
        .map_err(win_err("IWICImagingFactory::CreateEncoder"))?;

    // SAFETY: `encoder` and `stream` are valid COM objects.
    unsafe { encoder.Initialize(&stream, WICBitmapEncoderNoCache) }
        .map_err(win_err("IWICBitmapEncoder::Initialize"))?;

    let mut frame_opt = None;
    let mut props_opt = None;
    // SAFETY: `encoder` is initialized; out-pointers receive newly created COM objects.
    unsafe { encoder.CreateNewFrame(&raw mut frame_opt, &raw mut props_opt) }
        .map_err(win_err("IWICBitmapEncoder::CreateNewFrame"))?;

    let frame = frame_opt.ok_or_else(|| UiError::Windows {
        context: "IWICBitmapEncoder::CreateNewFrame returned null frame",
        source: windows::core::Error::empty(),
    })?;

    let mut pixel_format = GUID_WICPixelFormat32bppBGRA;
    // SAFETY: `frame` and `wic_bitmap` are valid COM interfaces; `WriteSource` accepts
    // any `IWICBitmapSource` (which `IWICBitmap` inherits from).
    unsafe {
        frame
            .Initialize(props_opt.as_ref())
            .map_err(win_err("IWICBitmapFrameEncode::Initialize"))?;
        frame
            .SetSize(width, height)
            .map_err(win_err("IWICBitmapFrameEncode::SetSize"))?;
        frame
            .SetPixelFormat(&raw mut pixel_format)
            .map_err(win_err("IWICBitmapFrameEncode::SetPixelFormat"))?;
        frame
            .WriteSource(wic_bitmap, std::ptr::null())
            .map_err(win_err("IWICBitmapFrameEncode::WriteSource"))?;
        frame
            .Commit()
            .map_err(win_err("IWICBitmapFrameEncode::Commit"))?;
        encoder
            .Commit()
            .map_err(win_err("IWICBitmapEncoder::Commit"))?;
    }

    read_all_stream_bytes(&stream)
}

fn read_all_stream_bytes(stream: &IStream) -> Result<Vec<u8>, UiError> {
    let mut stat = STATSTG::default();
    // SAFETY: `stream` is valid and `STATFLAG_NONAME` avoids allocating a `pwcsName`.
    unsafe { stream.Stat(&raw mut stat, STATFLAG_NONAME) }.map_err(win_err("IStream::Stat"))?;

    let total_len = usize::try_from(stat.cbSize).map_err(|_| UiError::StreamOverflow)?;
    // SAFETY: `stream` is valid; seeking to offset 0 rewinds to the start of the encoded PNG.
    unsafe { stream.Seek(0, STREAM_SEEK_SET, None) }.map_err(win_err("IStream::Seek"))?;

    let mut buffer = vec![0_u8; total_len];
    let mut offset = 0_usize;
    while offset < total_len {
        let remaining = u32::try_from(total_len - offset).unwrap_or(u32::MAX);
        let mut bytes_read = 0_u32;
        // SAFETY: `buffer[offset..]` has at least `remaining` writable bytes.
        let hr = unsafe {
            stream.Read(
                buffer.as_mut_ptr().add(offset).cast(),
                remaining,
                Some(&raw mut bytes_read),
            )
        };
        if hr.is_err() {
            return Err(UiError::Windows {
                context: "IStream::Read",
                source: windows::core::Error::from(hr),
            });
        }
        if bytes_read == 0 {
            break;
        }
        offset += bytes_read as usize;
    }
    buffer.truncate(offset);

    Ok(buffer)
}

/// Decodes PNG bytes into `(width, height, rgba_pixels)` using WIC.
pub fn decode_png_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), UiError> {
    if png_bytes.is_empty() || u32::try_from(png_bytes.len()).is_err() {
        return Err(UiError::StreamOverflow);
    }

    let _com = ComGuard::init()?;

    // SAFETY: COM is initialized on this thread; `CLSID_WICImagingFactory` is an in-proc
    // system COM class implementing `IWICImagingFactory`.
    let wic_factory: IWICImagingFactory =
        unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
            .map_err(win_err("CoCreateInstance(CLSID_WICImagingFactory)"))?;

    // SAFETY: `wic_factory` is a valid COM interface pointer.
    let wic_stream = unsafe { wic_factory.CreateStream() }
        .map_err(win_err("IWICImagingFactory::CreateStream"))?;

    // SAFETY: `png_bytes` remains valid and immutable for the entire lifetime of `wic_stream`
    // within this function.
    unsafe { wic_stream.InitializeFromMemory(png_bytes) }
        .map_err(win_err("IWICStream::InitializeFromMemory"))?;

    // SAFETY: `wic_stream` is initialized with valid memory; null vendor GUID selects the default PNG codec.
    let decoder = unsafe {
        wic_factory.CreateDecoderFromStream(
            &wic_stream,
            std::ptr::null(),
            WICDecodeMetadataCacheOnLoad,
        )
    }
    .map_err(win_err("IWICImagingFactory::CreateDecoderFromStream"))?;

    // SAFETY: `decoder` is a valid WIC decoder; frame 0 is the primary image frame.
    let frame = unsafe { decoder.GetFrame(0) }.map_err(win_err("IWICBitmapDecoder::GetFrame"))?;

    let mut width = 0_u32;
    let mut height = 0_u32;
    // SAFETY: `frame` is a valid `IWICBitmapFrameDecode`; out-pointers are valid mutable references.
    unsafe { frame.GetSize(&raw mut width, &raw mut height) }
        .map_err(win_err("IWICBitmapFrameDecode::GetSize"))?;

    if width == 0 || height == 0 || width > MAX_SURFACE_DIMENSION || height > MAX_SURFACE_DIMENSION
    {
        return Err(UiError::InvalidDimensions { width, height });
    }

    // SAFETY: `wic_factory` is a valid COM interface pointer.
    let converter = unsafe { wic_factory.CreateFormatConverter() }
        .map_err(win_err("IWICImagingFactory::CreateFormatConverter"))?;

    // SAFETY: `frame` implements `IWICBitmapSource`; converting to 32bpp RGBA with no palette.
    unsafe {
        converter.Initialize(
            &frame,
            &GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone,
            None,
            0.0,
            WICBitmapPaletteTypeMedianCut,
        )
    }
    .map_err(win_err("IWICFormatConverter::Initialize"))?;

    let stride = width.checked_mul(4).ok_or(UiError::StreamOverflow)?;
    let total_bytes = usize::try_from(stride)
        .ok()
        .and_then(|s| usize::try_from(height).ok().and_then(|h| s.checked_mul(h)))
        .ok_or(UiError::StreamOverflow)?;

    let mut pixels = vec![0_u8; total_bytes];
    // SAFETY: `pixels` has exact capacity `stride * height` bytes and `std::ptr::null()` copies the full image.
    unsafe { converter.CopyPixels(std::ptr::null(), stride, &mut pixels) }
        .map_err(win_err("IWICFormatConverter::CopyPixels"))?;

    Ok((width, height, pixels))
}

/// Offscreen WARP software renderer implementing [`SubtitleRenderer`] for wiring & smoke tests.
#[derive(Debug)]
pub struct WarpSubtitleRenderer {
    width: u32,
    height: u32,
    last_png: Option<Vec<u8>>,
}

impl WarpSubtitleRenderer {
    /// Creates a renderer targeting an offscreen surface of `width x height` pixels.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            last_png: None,
        }
    }

    /// Returns the most recently rendered PNG bytes, if any.
    pub fn last_png(&self) -> Option<&[u8]> {
        self.last_png.as_deref()
    }
}

impl SubtitleRenderer for WarpSubtitleRenderer {
    fn render_text(&mut self, text: &str) -> Result<(), PortError> {
        let png = render_subtitle_surface_png(text, self.width, self.height)
            .map_err(|err| PortError::Ui(err.to_string()))?;
        self.last_png = Some(png);
        Ok(())
    }
}
