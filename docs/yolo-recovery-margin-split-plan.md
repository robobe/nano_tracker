# Split the YOLO recovery margin 70% forward and 30% backward

- Keep the Kalman predicted box as the base. Split the existing extra margin on each moving axis into 70% in the direction of projected velocity and 30% opposite it.
- Divide the margin equally on stationary axes and keep the NanoTracker hint crop symmetric. Keep the current margin budget and frame cap. Clip at the image boundary without shifting the clipped margin to the other side.
- Put the backward fraction in the edge configuration. Log forward and backward distances before clipping and display the clipped crop with the existing magenta overlay.
- Verify positive and negative velocity, stationary and hint symmetry, and image clipping. Compare the logged margins with a Car1 recovery overlay and update the pipeline design.
