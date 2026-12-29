# Project Gallery

A dependency-free GitHub Pages gallery for RallyLens, SAMS, diabetes screening and stock forecasting.

## Preview

From this folder run

```sh
python3 -m http.server 8000
```

Open http://localhost:8000. The source viewer uses HTTP requests to load files.

## Publish with GitHub Pages

1. Create a repository on GitHub, for example `project-gallery`.
2. Copy the **contents** of this folder into the repository root, including `.nojekyll`.
3. Commit and push the files to the `main` branch.
4. In the repository, open **Settings → Pages**. Under **Build and deployment**, choose **Deploy from a branch**, then `main` and `/(root)`. Save.
5. GitHub will show the published URL in the Pages settings when deployment finishes.

For a project repository the address usually has the form `https://USERNAME.github.io/project-gallery/`.

## System demos

GitHub Pages serves static files. RallyLens and SAMS require separate application hosting. Set the public HTTPS URLs in `hostedDemos` in `projects.js` once those apps are deployed. Until then, the gallery shows setup instructions.

SAMS needs a separately configured MySQL database. Keep credentials in server-side environment variables or a secrets manager. The database configuration file, virtual environments, model weights and videos are deliberately excluded from this gallery.

## Source and notebooks

The viewer loads snapshots from `source/` and `notebooks/`. The notebooks contain the supplied code and Markdown with outputs and notebook metadata removed. The notebook viewer includes a download link for opening the file in Jupyter. Add new source files to `sources.js` when updating the snapshots.

The SAMS source snapshot includes its Flask app, template and frontend assets. Database configuration is excluded. The RallyLens snapshot includes its Streamlit entry point and Python modules. Review project permissions and source contents before making the repository public.
