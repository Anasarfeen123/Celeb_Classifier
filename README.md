<div align="center">

# Celebrity Lookalike Finder

Take a photo and see which of 142 film stars you look most like.

[![Try it in your browser](https://img.shields.io/badge/Try%20it%20in%20your%20browser-a84b00?style=for-the-badge)](https://anasarfeen123.github.io/Celeb_Classifier/)

[![Licence: GPL-3.0](https://img.shields.io/badge/licence-GPL--3.0-59636e)](LICENSE)

![The start page: a dressing-room mirror ringed with light bulbs, with buttons to use the camera or choose a photo](docs/screenshot.png)

</div>

- **Private:** the matching happens on your device. Your photo is never uploaded or saved.
- **Your top five:** your closest match appears in the mirror next to yours, followed by four more.
- **Pick a crowd:** compare yourself with everyone, Indian cinema or Hollywood.
- **Share it:** save the two mirrors as a picture.

## How it works

1. **Find the face.** A small model finds your face and the shape of it.
2. **Describe it** as 128 numbers, using a model trained to tell faces apart.
3. **Compare** those numbers with each star's average, worked out from many photos of them.
4. **Say how close it is** in words, including when nobody is a good match.

## How good is it?

The first version used ResNet50, which was trained to recognise objects rather than faces. I tested both on the same photos, leaving out the photo being tested each time:

| | Right star first | In the top five |
|---|---|---|
| First version (ResNet50) | 19% | 46% |
| This version | 89% | 96% |

I also gave the new version one photo of each star that it had never seen. It put the right name first for 134 of the 142.

> [!NOTE]
> This is for fun. It always finds someone, even if nobody looks much like you, and models like this are less reliable for some groups of people than others. Don't use it to work out who somebody is.

## Run it yourself

```bash
git clone --depth 1 https://github.com/Anasarfeen123/Celeb_Classifier.git
cd Celeb_Classifier
python3 -m http.server 8000 -d site
```

Then open <http://localhost:8000>. Run the tests with `npm test` (Node 22, nothing to install).

## The original Python version

The first version, a [Streamlit](https://streamlit.io) app, is still here in `app.py`. The photos it used have been removed, so collect your own first:

```bash
pip install -r requirements.txt icrawler
python extract_dataset.py               # download photos using Bing image search
python namexExtractor.py                # list them
python generate_features.py --balance   # turn them into numbers
streamlit run app.py
```

Search results are usually copyrighted, so keep those photos to yourself.

## How it's organised

| Where | What it is |
|---|---|
| `site/` | The website |
| `site/match.js` | The comparing and the wording |
| `site/people.json` | Each star's numbers and photo credit |
| `tests/` | Checks on the matching, the data and the credits |
| `app.py`, `generate_features.py` and the other Python files | The original version |

## Credits and licence

The code is [GPL-3.0](LICENSE). The website's photos come from Wikimedia Commons, each under its own licence, and every photographer is credited on the page. The people in them have nothing to do with this project.

The face models and code are from [face-api](https://github.com/vladmandic/face-api) (MIT), and the lettering is [Poppins](https://fonts.google.com/specimen/Poppins) (SIL Open Font Licence).
