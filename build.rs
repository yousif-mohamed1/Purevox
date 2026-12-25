fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    let mut r = winresource::WindowsResource::new();
    r.set_icon("assets/icon.ico").set("ProductName", "Voice Lab").set("FileDescription", "Voice Lab");
    r.compile().expect("could not embed the icon");
}
