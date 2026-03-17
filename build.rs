use cc;

fn main() {
    // println!("cargo:rerun-if-changed=src/share_mem_sharpening.cu");

    let mut builder = cc::Build::new();
    let cuda_path = "/usr/local/cuda";

    builder
        .cuda(true)
        .file("src/share_mem_sharpening.cu")
        // .file("src/sharpening.cu")
        // .flag("-arch=sm_100")
        .flag("-O3");
    println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
    println!("cargo:rustc-link-lib=cudart");
    builder.compile("cuda_kernel");
}
