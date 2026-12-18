# FreshScan – Frontend

React-based frontend for the FreshScan Smart Food Freshness Checker.

## Features
- Upload fruit and vegetable images.
- Preview uploaded images before analysis.
- Drag and drop image upload.
- Validate image type and file size.
- Send images to the backend for prediction.
- Display predicted fruit name and confidence score.
- Display freshness level and confidence score.

## Technologies
- React 19
- Vite
- JavaScript
- CSS

## Project Structure

```text
frontend/
├── src/
│   ├── App.jsx
│   ├── Home.jsx
│   ├── Result.jsx
│   ├── style.css
│   └── index.css
├── public/
├── package.json
├── package-lock.json
└── README.md
```

## Requirements
- Node.js
- npm
- Running FreshScan FastAPI backend

## Installation

Navigate to the frontend directory and install dependencies:

```bash
npm ci
```

## Run Development Server

```bash
npm run dev
```

Open the local URL displayed in the terminal (usually `http://localhost:5173/`).

## Production Build

```bash
npm run build
```

## Backend API Integration

The frontend communicates with the FastAPI backend through:

`POST http://localhost:8000/predict`

- Request format: `multipart/form-data`
- Image field: `file`
- Supported image formats: JPEG, PNG, BMP, WEBP
- Maximum image size: 10 MB

The backend handles image preprocessing and returns:

- `fruit`
- `fruit_confidence`
- `freshness`
- `freshness_confidence`

**Important:** The backend must be running locally on port `8000` for image predictions to work.

## Notes
The frontend sends the original uploaded image without resizing or preprocessing. All model preprocessing is handled by the backend.
