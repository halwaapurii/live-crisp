use tray_icon::Icon;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayState {
    Active,
    Bypass,
    Error,
}

/// Generate a crisp 32x32 RGBA system tray icon procedurally (rounded dark badge + colored audio waveform bars).
pub fn create_tray_icon(state: TrayState) -> Icon {
    const SIZE: usize = 32;
    let mut rgba = vec![0u8; SIZE * SIZE * 4];

    let (accent_r, accent_g, accent_b) = match state {
        TrayState::Active => (52u8, 211u8, 153u8),  // Mint emerald
        TrayState::Bypass => (251u8, 191u8, 36u8),  // Amber
        TrayState::Error => (248u8, 113u8, 113u8),  // Coral red
    };

    let bg = (18u8, 24u8, 33u8);
    let border = (42u8, 52u8, 66u8);

    // 5 vertical equalizer bars (x range, half-height)
    let bars: [(usize, usize, f32); 5] = [
        (6, 8, 4.0),
        (10, 12, 8.0),
        (14, 17, 11.0),
        (19, 21, 8.0),
        (23, 25, 4.5),
    ];

    let cx = 15.5f32;
    let cy = 15.5f32;
    let radius = 14.5f32;

    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();

            let idx = (y * SIZE + x) * 4;
            if dist > radius + 0.5 {
                continue;
            }

            let alpha = if dist > radius - 0.5 {
                ((radius + 0.5 - dist).clamp(0.0, 1.0) * 255.0) as u8
            } else {
                255
            };

            let mut in_bar = false;
            for &(x0, x1, half_h) in &bars {
                if x >= x0 && x <= x1 && (y as f32 - cy).abs() <= half_h {
                    in_bar = true;
                    break;
                }
            }

            let (r, g, b) = if in_bar {
                (accent_r, accent_g, accent_b)
            } else if dist > radius - 1.8 {
                if state == TrayState::Active {
                    (accent_r / 2, accent_g / 2, accent_b / 2)
                } else {
                    border
                }
            } else {
                bg
            };

            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = alpha;
        }
    }

    Icon::from_rgba(rgba, SIZE as u32, SIZE as u32).expect("valid 32x32 RGBA tray icon")
}
