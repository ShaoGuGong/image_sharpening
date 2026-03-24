use clap::Parser;
use std::fs::{self, File};
use std::path::Path;
use std::process::exit;
use std::time::Instant;

use image_sharpening::{image_sharpening, read_ppm, write_ppm};

extern "C" {
    fn launch_image_sharpening(
        h_pixels: *mut u8,
        width: i32,
        height: i32,
        kernel_size: i32,
        sigma: f32,
        amount: f32,
    );
}

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    input_image_path: String,
    output_dir: String,

    #[arg(short, long, default_value_t = false)]
    use_cpu: bool,
    #[arg(short, long, default_value_t = 3.0)]
    sigma: f32,
    #[arg(short, long, default_value_t = 1.0)]
    amount: f32,
}

fn main() {
    let args = Args::parse();
    let sigma: f32 = args.sigma;
    let amount: f32 = args.amount;

    if sigma >= 85.33333 || sigma <= 0.0 {
        println!("Sigma must be in the range (0, 85.33333)");
        exit(1);
    }

    let image_path = Path::new(&args.input_image_path);
    if !image_path.is_file() {
        println!("{} is not a file", args.input_image_path);
        exit(1);
    }
    let Ok(file) = File::open(image_path) else {
        println!("Can't not open file {}", args.input_image_path);
        exit(1);
    };

    let output_dir = Path::new(&args.output_dir);
    if !output_dir.exists() {
        if let Err(e) = fs::create_dir_all(output_dir) {
            println!("Can't not create dir {} {}", args.output_dir, e);
            exit(1);
        }
    }

    let (header, mut cpu_pixels) = read_ppm(file).unwrap_or_else(|e| {
        println!("{e}");
        exit(1);
    });

    println!("{}", "-".repeat(50));
    print!("Header :\n{}", header);
    println!("{}\n", "-".repeat(50));
    let mut gpu_pixels = cpu_pixels.clone();
    let kernel_size = (sigma * 3.0).ceil() as i32 * 2 + 1;
    let gpu_start = Instant::now();
    unsafe {
        launch_image_sharpening(
            gpu_pixels.as_mut_ptr(),
            header.width,
            header.height,
            kernel_size,
            sigma,
            amount,
        );
    }
    let gpu_duration = gpu_start.elapsed();
    let output_file_name = format!(
        "sharpened_{}",
        args.input_image_path
            .split('/')
            .last()
            .unwrap_or("output")
            .split('.')
            .next()
            .unwrap_or("output")
    );
    let gpu_output_path = output_dir.join(format!("{}_gpu.ppm", output_file_name));
    if let Err(e) = write_ppm(gpu_output_path.as_path(), &header, &gpu_pixels) {
        println!("Can't write gpu image {e}");
        exit(1);
    }

    println!("{}", "-".repeat(50));
    println!("Success sharpening:\n\t{} ", args.input_image_path);
    println!("GPU {:.4} ms", gpu_duration.as_secs_f32() * 1e3);
    if args.use_cpu {
        let cpu_start = Instant::now();
        image_sharpening(
            &mut cpu_pixels,
            header.width,
            header.height,
            kernel_size,
            sigma,
            amount,
        );
        let cpu_duration = cpu_start.elapsed();
        let cpu_output_path = output_dir.join(format!("{}_cpu.ppm", output_file_name));

        if let Err(e) = write_ppm(cpu_output_path.as_path(), &header, &cpu_pixels) {
            println!("Can't write cpu image {e}");
            exit(1);
        }

        println!("CPU {:.4} ms", cpu_duration.as_secs_f32() * 1e3);
        println!(
            "Speedup: \x1b[91m{:.2}\x1b[0mX",
            cpu_duration.as_secs_f32() / gpu_duration.as_secs_f32()
        );
    }
    println!("{}", "-".repeat(50));
}
