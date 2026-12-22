# Celebrity Lookalike Finder

Take a photo and see which celebrities you look most like.

### [Try it in your browser →](https://celebritylookalike.streamlit.app/)

It's hosted for free, so it may need a minute to wake up. Allow camera access when your browser asks.

## How it works

1. **Find the face** in your photo with OpenCV and crop to it.
2. **Clean it up** by improving contrast and reducing noise.
3. **Describe it** as 2,048 numbers using ResNet50, a neural network trained on everyday images.
4. **Compare** those numbers with photos of about 140 celebrities, using cosine similarity.
5. **Show** the five closest matches.

You can turn face detection, clean-up and the top-five list on or off in the app.

> [!NOTE]
> This is for fun. ResNet50 was trained to recognise objects, not people, so lighting, pose and background affect the result. A high score doesn't mean two people really look alike, and the app can't identify anyone.

**For better matches:** use good light, face the camera and take off sunglasses or hats.

## Run it yourself

You need Python 3.9 or newer. The download is about 300 MB because it includes the photos.

```bash
git clone https://github.com/Anasarfeen123/Celeb_Classifier.git
cd Celeb_Classifier
pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>.

## Use different celebrities

```bash
python extract_dataset.py               # download photos using Bing image search
python namexExtractor.py                # list the photos in filenames.pkl
python generate_features.py --balance   # turn them into numbers
```

The last command rebuilds `features.pkl` and `filenames_processed.pkl`, which the app reads when it starts.

## How it's organised

| File | What it does |
|---|---|
| `app.py` | The web app |
| `extract_dataset.py` | Downloads the photos |
| `namexExtractor.py` | Lists the photos for the next step |
| `generate_features.py` | Turns each photo into numbers |
| `data/` | The photos, one folder per person |

## Licence

[GPL-3.0](LICENSE)
