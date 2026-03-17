use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use itertools::iproduct;

#[derive(Debug, Clone, Copy)]
pub struct PpmHeader {
    pub width: i32,
    pub height: i32,
    pub max_val: i32,
}

impl PpmHeader {
    #[inline]
    pub fn new(width: i32, height: i32, max_val: i32) -> Self {
        Self {
            width,
            height,
            max_val,
        }
    }
}

impl fmt::Display for PpmHeader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P6\n{} {}\n{}\n", self.width, self.height, self.max_val)
    }
}

pub fn read_ppm(input_file: File) -> io::Result<(PpmHeader, Vec<u8>)> {
    let mut reader = BufReader::new(input_file);
    let mut header_vals = Vec::new();
    let mut line = String::new();

    while header_vals.len() < 4 {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "File to short"));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for part in trimmed.split_whitespace() {
            header_vals.push(part.to_string());
        }
    }

    if header_vals[0] != "P6" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid File Type. PPM type is not P6",
        ));
    }

    let width: i32 = header_vals[1]
        .parse()
        .map_err(|_| io::ErrorKind::InvalidData)?;
    let height: i32 = header_vals[2]
        .parse()
        .map_err(|_| io::ErrorKind::InvalidData)?;
    let max_val: i32 = header_vals[3]
        .parse()
        .map_err(|_| io::ErrorKind::InvalidData)?;
    let mut pixels = vec![0_u8; (width * height * 3) as usize];
    reader.read_exact(&mut pixels)?;

    Ok((PpmHeader::new(width, height, max_val), pixels))
}

pub fn write_ppm(output_path: &Path, header: &PpmHeader, pixels: &[u8]) -> io::Result<()> {
    let output_file = File::create(output_path)?;
    let mut writer = BufWriter::new(output_file);
    write!(writer, "{header}")?;
    writer.write_all(pixels)?;
    writer.flush()?;
    Ok(())
}

#[inline]
pub fn invert_colors(pixels: &mut Vec<u8>) {
    pixels.iter_mut().for_each(|p| {
        *p = !*p;
    });
}

fn get_gaussian_kernel_1d(kernel_size: i32, sigma: f32) -> Vec<f32> {
    let mut kernel = vec![0.0; kernel_size as usize];
    let k = kernel_size >> 1;
    let sum = (-k..=k).enumerate().fold(0.0, |sum, (idx, x)| {
        let x = x as f32;
        let val = (-(x.powi(2)) / (2.0 * sigma.powi(2))).exp();
        kernel[idx] = val;
        sum + val
    });
    kernel.iter_mut().for_each(|p| *p /= sum);
    kernel
}

#[inline]
fn get_pixel_offset(x: i32, y: i32, width: i32) -> usize {
    (y * width + x) as usize * 3
}

fn blur_image(pixels: &Vec<u8>, width: i32, height: i32, kernel_size: i32, sigma: f32) -> Vec<u8> {
    let kernel = get_gaussian_kernel_1d(kernel_size, sigma);
    let mut buffer = vec![0; pixels.len()];
    let mut output = vec![0; pixels.len()];
    for (y, x) in iproduct!(0..height, 0..width) {
        let center_offset = get_pixel_offset(x, y, width);
        let mut sum = [0.0, 0.0, 0.0];
        for i in 0..kernel_size {
            let dx = i as i32 - (kernel_size as i32 >> 1);
            let offset = get_pixel_offset((x + dx).clamp(0, width - 1), y, width);
            let k_val = kernel[i as usize];
            for channel in 0..3 {
                sum[channel] += pixels[offset + channel] as f32 * k_val;
            }
        }
        for channel in 0..3 {
            buffer[center_offset + channel] = sum[channel].clamp(0.0, 255.0) as u8;
        }
    }
    for (y, x) in iproduct!(0..height, 0..width) {
        let center_offset = get_pixel_offset(x, y, width);
        let mut sum = [0.0, 0.0, 0.0];
        for i in 0..kernel_size {
            let dy = i as i32 - (kernel_size as i32 >> 1);
            let offset = get_pixel_offset(x, (y + dy).clamp(0, height - 1), width);
            let k_val = kernel[i as usize];
            for channel in 0..3 {
                sum[channel] += buffer[offset + channel] as f32 * k_val;
            }
        }
        for channel in 0..3 {
            output[center_offset + channel] = sum[channel].clamp(0.0, 255.0) as u8;
        }
    }
    output
}

pub fn image_sharpening(
    pixels: &mut Vec<u8>,
    width: i32,
    height: i32,
    kernel_size: i32,
    sigma: f32,
    amount: f32,
) {
    let blur = blur_image(pixels, width, height, kernel_size, sigma);
    pixels.iter_mut().zip(blur.iter()).for_each(|(p, b)| {
        let diff = amount * (*p as f32 - *b as f32);
        *p = (*p as f32 + diff).clamp(0.0, 255.0) as u8;
    });
}
