#[cfg(target_os = "windows")]
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=../../installer/assets/audex.ico");

    #[cfg(target_os = "windows")]
    compile_windows_resources();
}

#[cfg(target_os = "windows")]
fn compile_windows_resources() {
    let version = env!("CARGO_PKG_VERSION");

    let mut res = winresource::WindowsResource::new();
    res.set("ProductName", "Audex")
        .set(
            "FileDescription",
            "Audex - Real-time local Windows audio transcription",
        )
        .set("OriginalFilename", "audex.exe")
        .set("InternalName", "audex")
        .set("FileVersion", version)
        .set("ProductVersion", version);

    let icon_rel_path = "../../installer/assets/audex.ico";
    if Path::new(icon_rel_path).is_file() {
        res.set_icon(icon_rel_path);
    }

    res.compile()
        .expect("failed to compile Windows resources for audex.exe");
}
