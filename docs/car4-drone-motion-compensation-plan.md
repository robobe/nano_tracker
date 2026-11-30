# Translation and rotation compensation for the Car4 GUI

- Estimate a rigid previous-to-current 2D transform using background corners, forward–backward Lucas–Kanade filtering, RANSAC inlier selection and an SVD rigid refit.
- Project only NanoTracker's search center. Keep its crop size and fall back for weak fits, invalid projections or shifts exceeding half the search side.
- Enable compensation by default in Car4. Disable Kalman correction while compensation is enabled and show the original search box in magenta when the orange crop moves.
- Verify synthetic translation, rotation and fallback. Compare matched Car4 frames on CUDA with compensation on and off, and document the colors and model limits.
