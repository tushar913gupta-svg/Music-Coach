# MusicCoach

Upload a song. It splits off the backing track, you record yourself singing or playing the other part in the browser, and it scores your pitch and timing against the original.

The scoring uses a pitch model I trained for this project, `music.pt`, with the training work in `music_coach.ipynb`. The Flask app handles the upload, separation, recording, and results pages around it.

## Running it

```
pip install flask flask-login flask-sqlalchemy torch librosa soundfile numpy scipy scikit-learn jams demucs faster-whisper
python app.py
```

Open http://localhost:5000 and register. You don't need to train anything, weights are committed. First upload will take a while because Demucs downloads its model the first time it runs.

## Pitch model

Audio goes to 16kHz mono and then into a log CQT. 120 bins from 32.7 Hz, 24 per octave so each bin is 50 cents, hop 160 which works out to one frame every 10ms. The network gets 64 frames centred on the frame it has to label, 640ms of context, and outputs 121 numbers: bins 0 to 119 plus an unvoiced class. When picking Hz I don't just take the winning bin. I average the bin frequencies weighted by the probabilities of the bins either side of it (±2). Without that the trace jumps in 50 cent steps which looks ugly on the canvas and messes up cents error a bit.

Architecture is four Conv1d layers with BatchNorm and ReLU between them, stride 2 every time, channels 64, 128, 256, 256, then mean over time and a 256 unit dense layer with dropout 0.5 before the final 121 outputs. About 750k parameters. It runs fine on CPU.

Training data was MIR-1K and GuitarSet because I needed one dataset for singing and one for guitar and didn't want two separate models. MIR-1K is 1000 singing clips with `.pv` files where the first column is pitch in semitones, 0 for unvoiced, those labels are at 50Hz so each CQT frame takes the nearest one. GuitarSet solo recordings have JAMS pitch contours and the matching was messier, a few annotations land between frames so I take the closest voiced observation within 30ms and tie-break by continuity with the previous frame. Exact logic is in `jams_to_frames` and `mir1k_to_frames` in the notebook.

Split is by person. GuitarSet players 00 to 03 train, 04 val, 05 test. MIR-1K singers sorted, first 13 train, next 3 val, rest test. That left 816 train clips (928,190 frames), 216 val, 148 test, with the test singers and guitarist held out from training by design.

Augmentation: random gain 0.5 to 1.5x, gaussian noise at 0.01, zero out a random 8 bin freq strip or 4 frame time strip, and about 20 percent of clips get lowpassed somewhere between 3 and 7kHz before the CQT. Adam 3e-5, weight decay 1e-3, label smoothing 0.03, batch 128, grad clip 3. Early stopping patience 10, it stopped itself at epoch 28. Best val loss 0.8986.

Exact bin val accuracy was 80.6%, and neighbouring bins are only 50 cents apart. On 8000 voiced frames with the weighted Hz trick: 89.3% within 50 cents on val, 91.1% on test, and within 25 cents 77.4% and 82.2%. Voicing F1 0.955 on both. Those are the numbers from the eval cell in the notebook.

Two thresholds aren't learned, I calibrated them after. Confidence threshold: swept 0.05 to 0.53 on val voicing F1, it was basically flat at the low end, 0.953 at 0.05 and 0.952 at 0.11, then falls off after 0.25. I just kept 0.05. For timing, I built pairs of GuitarSet takes, same piece versus different pieces, and grid searched tempo tolerance and onset count ratio for the best F1. Best was tempo within 10 BPM and ratio at least 0.60, F1 0.653 on that pair task. That gate is just a pre-check using those two features before the detailed timing comparison, which comes from DTW-aligning the onset times themselves. In scoring, if that gate fails the timing subscore is halved, pitch and octave still count.

Sanity check I ran in the notebook: a file against itself gives 100/100/100. A random pair of different pieces gave overall 23 and the gate flagged timing unreliable, which is what you want.

If you want to retrain, run `music_coach.ipynb` top to bottom. It expects `data/raw/guitarset/` with annotation and audio_mono_mic, and `data/raw/mir1k/` with Wavfile and PitchLabel, and saves the best checkpoint to `music.pt`.

## App

The Flask app covers accounts, the song library, and albums for grouping songs. Upload accepts mp3, wav, flac, m4a, ogg, and webm up to a 150MB cap, and separation runs on a thread after upload while the song sits at "separating" until it's done. Guitar mode uses htdemucs_6s and prefers guitar.wav, falls back to other.wav if that stem doesn't exist, which does happen. Vocals mode uses htdemucs with two stems.

Practice page plays the backing track plus optionally the guide stem at a volume you control, records the mic at 16kHz, draws the reference pitch in orange and yours in teal as you go. It polls `/api/pitch` about every 1.2 seconds. Lyrics come from faster-whisper base on the vocal stem and highlight word by word during playback.

Each song keeps its attempt history with pitch, octave, and timing scores broken out, plus a progress view and a target score you can set. The results page shows the breakdown for a take alongside your recent takes on the same song.

`inference.py` has the model definition and the `practice_report` scoring code, `separation.py` wraps the Demucs calls, and `lyrics.py` handles the Whisper transcription.
