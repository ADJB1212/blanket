# Blanket examples

Run these scripts from the repository root with Python 3.12+ and Blanket installed (`pip install pyblanket`). In a configured source checkout, use `uv run --no-sync python` in place of `python`. Each script accepts `--help`.

## Prepare product photos for the web

```sh
python examples/web_thumbnails.py photos/ web-thumbnails/ --max-bytes 100000
```

Creates 256 px and 640 px square WebPs in separate subfolders. The script corrects camera orientation, crops from the center, and searches for an encoding under the byte limit within a distortion tolerance. The compressor strips metadata, including ICC profiles. Start with sRGB photos to preserve their intended color. A decode error or missed budget stops the run and leaves earlier thumbnails in place. Use a fresh output directory to keep earlier runs separate.

## Remove recognized location metadata before sharing

```sh
python examples/remove_photo_location.py photo.jpg share.jpg
```

Removes GPS tags, known XMP and PNG text location fields, and opaque EXIF MakerNotes and thumbnails without re-encoding the pixels. ICC profiles and orientation metadata are preserved. Use the same extension for the output as the input. A photo can still reveal a location through visible content or custom metadata.

## Turn photographed receipts into a PDF

```sh
python examples/scan_documents.py expenses.pdf receipt-01.jpg receipt-02.jpg
```

Corrects camera orientation, detects each page's four corners, and straightens the page before adding it to the PDF. Supply photos in page order and place each page against a contrasting background with all four corners visible. The PDF contains images of the pages.

## Find likely duplicate photos

```sh
python examples/find_duplicate_photos.py photos/ --max-distance 6
```

Computes a perceptual hash of each JPEG, PNG, or WebP photo and prints candidate groups. A smaller distance is stricter. Groups can contain photos linked through an intermediate match, so check the results visually before deciding which files to keep. The script leaves the source files untouched.

## Convert an animated GIF for the web

```sh
python examples/animation_to_webp.py demo.gif demo.webp --speed 1.5
```

Converts displayed GIF or APNG frames to lossless animated WebP, scales their delays, and carries over the loop count when present. Use `--speed 1` for the original playback rate. Frame delays are rounded to WebP's millisecond resolution. The script keeps the frames in memory, so it suits short clips.

## Make a proof sheet for a photo shoot

```sh
python examples/photo_contact_sheet.py proof.png shoot/*.jpg --columns 5
```

Places each photo in a numbered grid in argument order, preserving its aspect ratio. The terminal output maps each number to its source path so reviewers can refer to a photo by number.

## Prepare a detector input

```sh
pip install numpy
python examples/prepare_model_input.py photo.jpg input.npy --size 640
```

Saves a float32 RGB array in channel-first order with values in `[0, 1]` for ordinary unsigned photos. The script preserves aspect ratio with centered padding and prints the resized content box and per-axis scales as JSON. To map a detection back to the orientation-corrected image, subtract the content box's left and top offsets, then divide by the respective scales. Adjust the size, padding, and normalization for your model.

## Watermark a photo with a logo

```sh
python examples/watermark_photo.py product.jpg logo.png watermarked.png
```

Scales the logo to fit the photo and composites it in the lower-right corner at 60% of its original opacity.

## Generate a social preview card

```sh
python examples/make_social_card.py cover.jpg social.png "A field guide to growing herbs indoors" --font headline.ttf
```

Produces a 1200 × 630 PNG with a cropped photo and a headline that wraps and shrinks to fit. Pass the TrueType or OpenType font you use for headlines.

## Compare JPEG and WebP quality

```sh
python examples/compare_photo_encodings.py product.jpg > encoding-scores.csv
```

Encodes the same opaque sRGB photo at three quality settings per format. The CSV shows byte counts and SSIMULACRA2 scores relative to the source pixels. Higher scores indicate a closer match. Use the report to compare settings at similar output sizes.

## Convert a wide-gamut photo to sRGB

```sh
python examples/convert_photo_to_srgb.py display-p3.jpg srgb.jpg
```

Uses the source photo's embedded ICC profile to convert its pixels, then writes a JPEG tagged with an sRGB profile. The input must be an 8-bit RGB image with an embedded profile.

## Trim a sprite's transparent padding

```sh
python examples/trim_sprite.py character.png character-tight.png
```

Writes a tight crop around the visible sprite and prints its original size, crop size, and offset as JSON. Use the offset when positioning the cropped sprite at its original location in an atlas or animation.

## Export a region from a large TIFF

```sh
python examples/crop_large_tiff.py survey.tif detail.png 1024 768 1536 1280
```

Exports the requested rectangle as a PNG while decoding only the intersecting TIFF strips or tiles. The right and bottom coordinates are exclusive. Use a TIFF with unsigned 8- or 16-bit samples and contiguous grayscale, RGB, or straight RGBA pixels. Blanket reads the encoded file into memory while decoding only the required raster region.

## Split a multi-page TIFF scan

```sh
python examples/split_tiff_pages.py archive-scan.tiff pages/
```

Writes `page-0001.png`, `page-0002.png`, and so on for grayscale or RGB scans. The TIFF is opened with a one-page cache so the script can export the pages without accumulating decoded rasters.

## Make a time-lapse from still photos

```sh
python examples/make_timelapse.py garden.mp4 garden/frame-*.jpg --fps 24
```

Streams photos to an AV1 MP4 at 1280 × 720, keeping the full photo visible with black padding. Frames follow argument order. Use zero-padded filenames when passing a shell glob. The finished video replaces an existing file at the destination on success.
