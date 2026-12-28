# Technology Explanation

**Pipeline:** Webcam frame (OpenCV) → MediaPipe Hands (palm detector + 21-point landmark model) → rule-based gesture classifier → temporal smoothing → on-screen label.

1. **OpenCV** captures frames, mirrors them and draws the overlay.
2. **MediaPipe Hands** (Google) finds the hand and returns 21 3D landmarks (wrist, knuckles, joints, fingertips). It runs on CPU in real time and needs no training from us.
3. **Classifier (`src/gesture.py`)**: a finger counts as *extended* when its tip is farther from the wrist than its middle joint. This distance test is rotation-invariant. The thumb is tested against the pinky base.
   | Gesture | Rule |
   |---|---|
   | Open Hand | all 4 fingers + thumb extended |
   | Fist | no finger extended, thumb tucked |
   | Thumbs Up | thumb extended, 4 fingers curled, thumb tip above thumb base and index knuckle |
   | Victory | index + middle extended, ring + pinky curled |
   | Unknown | anything else |
4. **Smoothing:** majority vote over the last 7 frames removes flicker.

**Why rules instead of training a model?** Only 4 gestures are needed; landmark geometry is accurate, transparent, instant to run and needs no dataset. Limitation: Thumbs Up assumes the hand is roughly upright; extending the gesture set would be done by training a small classifier on landmark vectors.
