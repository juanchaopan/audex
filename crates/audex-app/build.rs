#[cfg(target_os = "windows")]
use std::path::Path;

const ICON_REL_PATH: &str = "../../installer/assets/audex.ico";

fn main() {
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed={ICON_REL_PATH}");

    #[cfg(target_os = "windows")]
    compile_windows_resources();
}

#[cfg(target_os = "windows")]
fn compile_windows_resources() {
    assert!(
        Path::new(ICON_REL_PATH).is_file(),
        "missing required application icon at {ICON_REL_PATH}; expected canonical multi-resolution ICO"
    );

    let version = env!("CARGO_PKG_VERSION");

    let mut res = winresource::WindowsResource::new();
    res.set("ProductName", "Audex")
        .set(
            "FileDescription",
            "Real-time local Windows audio transcription",
        )
        .set("OriginalFilename", "audex.exe")
        .set("InternalName", "audex")
        .set("FileVersion", version)
        .set("ProductVersion", version)
        .set_icon(ICON_REL_PATH);

    res.compile()
        .expect("failed to compile Windows resources for audex.exe");
}
