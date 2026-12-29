mod page;
mod panel;
mod segment;

use crate::page::detect_panels;
use image::{DynamicImage, GenericImageView, RgbImage, Rgba};
use std::env;
use std::fs;

fn rect(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, c: Rgba<u8>, t: u32) {
    let (w, h) = img.dimensions();
    for x in x0..x1.min(w) {
        for dy in 0..t {
            if y0 + dy < h { img.put_pixel(x, y0 + dy, [c[0], c[1], c[2]].into()); }
            if y1 >= dy && y1 - dy < h { img.put_pixel(x, y1 - dy, [c[0], c[1], c[2]].into()); }
        }
    }
    for y in y0..y1.min(h) {
        for dx in 0..t {
            if x0 + dx < w { img.put_pixel(x0 + dx, y, [c[0], c[1], c[2]].into()); }
            if x1 >= dx { img.put_pixel(x1 - dx, y, [c[0], c[1], c[2]].into()); }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <image> <outdir> [--ltr]", args[0]);
        std::process::exit(2);
    }
    let ltr = args.iter().any(|a| a == "--ltr");
    let img = image::open(&args[1]).unwrap().to_rgb8();
    let (w, h) = img.dimensions();
    let panels = detect_panels(img.clone().into_raw(), w, h, ltr, None, true);
    let img = DynamicImage::from(img);
    fs::create_dir_all(&args[2]).unwrap();
    let mut json = String::from("[\n");
    for (i, panel) in panels.iter().enumerate() {
        let (x, y) = (panel.x as u32, panel.y as u32);
        let (r, b) = (panel.r as u32, panel.b as u32);
        img.view(x, y, r - x, b - y).to_image().save(format!("{}/panel_{i:02}.png", args[2])).unwrap();
        json.push_str(&format!("  {{\"index\": {i}, \"x\": {x}, \"y\": {y}, \"r\": {r}, \"b\": {b}, \"w\": {}, \"h\": {}}}", r - x, b - y));
        if i + 1 < panels.len() { json.push_str(",\n"); }
    }
    json.push_str("\n]\n");
    fs::write(format!("{}/panels.json", args[2]), &json).unwrap();
    let mut ov = img.to_rgb8();
    for (i, panel) in panels.iter().enumerate() {
        let col = match i % 4 { 0 => Rgba([255,0,0,255]), 1 => Rgba([0,180,0,255]), 2 => Rgba([0,0,255,255]), _ => Rgba([255,140,0,255]) };
        rect(&mut ov, panel.x as u32, panel.y as u32, panel.r as u32, panel.b as u32, col, 4);
    }
    DynamicImage::ImageRgb8(ov).save(format!("{}/overlay.png", args[2])).unwrap();
    println!("{} panels -> {}", panels.len(), args[2]);
}
