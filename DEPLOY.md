# Cloud Deployment Guide — Streamlit Community Cloud

Deploy this dashboard permanently online for free on **Streamlit Community Cloud** (`share.streamlit.io`) so it stays accessible 24/7 even when your laptop is turned off.

---

## 1. Prerequisites

- A free [GitHub](https://github.com) account.
- A free [Streamlit Community Cloud](https://share.streamlit.io) account (sign in with GitHub).
- **Git** installed locally.
  - Check if Git is installed: `git --version`
  - If not installed on Windows, install it in PowerShell with:
    ```powershell
    winget install --id Git.Git -e --source winget
    ```
    (or download from [git-scm.com/downloads](https://git-scm.com/downloads)), then restart your terminal.

---

## 2. Create a Public GitHub Repository

1. Go to [github.com/new](https://github.com/new).
2. Repository name: e.g. `optical-fiber-digital-twin`.
3. Visibility: **Public** (required for free unlimited Streamlit Community Cloud apps).
4. Leave **"Add a README file"**, **".gitignore"**, and **"License"** unchecked (this folder already contains them).
5. Click **Create repository** and copy the HTTPS URL, e.g.:
   `https://github.com/<your-username>/optical-fiber-digital-twin.git`

---

## 3. Initialize Git & Push Your Project

Run these commands inside your project folder (`optical_fiber_digital_twin`):

```powershell
cd C:\Users\Zbook\Desktop\optical_fiber_digital_twin

git init
git branch -M main
git add .
git commit -m "Prepare Optical Fibre Digital Twin for Streamlit Community Cloud"

git remote add origin https://github.com/<your-username>/optical-fiber-digital-twin.git
git push -u origin main
```

> **Note about `outputs/`:** The `outputs/` folder is intentionally listed in `.gitignore`. `app.py` computes every 3D scene, chart, and export table live in memory and never reads from `outputs/`, keeping the repository lightweight. Anyone who wants the 10 static 300 dpi report PNGs and tables locally can regenerate them anytime with `python main.py`.

---

## 4. Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** -> **Deploy a public app from GitHub** (or **Yup, I have an app**).
3. Fill in the deployment form:
   - **Repository:** `<your-username>/optical-fiber-digital-twin`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** choose a memorable subdomain, e.g. `optical-fiber-digital-twin`
4. Click **Advanced settings...** and set:
   - **Python version:** **`3.12`**
5. Click **Deploy!**

Streamlit Community Cloud will install all dependencies from `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `plotly`, `pandas`, `streamlit>=1.49`, `tabulate>=0.9`), apply `.streamlit/config.toml`, and launch `app.py` in about 1–3 minutes.

---

## 5. Updating the Live Cloud App

Whenever you edit the code locally, commit and push to GitHub — Streamlit Community Cloud automatically detects the push and redeploys within seconds:

```powershell
git add .
git commit -m "Describe your update"
git push
```

---

## 6. Cloud Troubleshooting

- **First-load warmup:** The initial load builds the PRBS-11 time-domain frame and BER curve (~3–6 s); subsequent slider moves and preset switches hit `@st.cache_data` (bounded via `max_entries` to stay comfortably within Community Cloud RAM limits).
- **Sleep mode on free tier:** If nobody opens the app for ~24 hours, Community Cloud puts it to sleep; clicking the wake-up button brings it back online in ~30 seconds. Open it 5 minutes before your defense so it is warm and cached!
- **Dependency build issues:** Verify **Python version = 3.12** under App Settings -> Advanced settings (never use pre-release Python versions without binary wheels).
