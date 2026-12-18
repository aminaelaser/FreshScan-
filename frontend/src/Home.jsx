
import { useState } from "react";
import Result from "./Result";

const API_URL = "http://localhost:8000/predict";

function Home() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  function handleFile(file) {
    if (!file) return;

    const allowedTypes = [
      "image/jpeg",
      "image/png",
      "image/bmp",
      "image/webp",
    ];

    if (!allowedTypes.includes(file.type)) {
      setError("Please upload a JPG, PNG, BMP, or WEBP image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
  }

  function handleDragOver(e) {
    e.preventDefault();
    setIsDragging(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    setIsDragging(false);
  }

  function handleDrop(e) {
    e.preventDefault();
    setIsDragging(false);
    handleFile(e.dataTransfer.files[0]);
  }

  async function analyzeImage() {
    if (!image) {
      setError("Please upload an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", image);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Analysis failed. Please try again."
        );
      }

      setResult({
        fruit: data.fruit,
        fruitConfidence: Number(data.fruit_confidence) * 100,
        freshness: data.freshness,
        freshnessConfidence: Number(data.freshness_confidence) * 100,
      });
    } catch (err) {
      if (err instanceof TypeError) {
        setError(
          "Cannot connect to FreshScan server. Make sure the Backend is running."
        );
      } else {
        setError(err.message || "Something went wrong. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    if (preview) URL.revokeObjectURL(preview);

    setImage(null);
    setPreview("");
    setResult(null);
    setError("");
  }

  return (
    <div className="app">
      <nav className="navbar">
        <a className="brand" href="#">
          <span className="brand-icon">✳</span>
          Fresh<span>Scan</span>
        </a>

        <div className="nav-links">
          <a href="#home">Home</a>
          <a href="#how-it-works">How it works</a>
          <a href="#scanner">Try it</a>
        </div>

        <a className="nav-button" href="#scanner">Get Started ↗</a>
      </nav>

      <main>
        <section className="hero" id="home">
          <div className="hero-content">
            <div className="eyebrow">
              <span className="live-dot"></span>
              AI-POWERED FOOD ANALYSIS
            </div>

            <h1>
              Know your food.
              <br />
              <span>Keep it fresh.</span>
            </h1>

            <p className="hero-description">
              Discover the freshness of your fruits in seconds.
              Just upload a photo and let FreshScan do the rest.
            </p>

            <div className="hero-actions">
              <a href="#scanner" className="primary-button">
                Start scanning <span>↗</span>
              </a>
              <a href="#how-it-works" className="secondary-button">
                How it works
              </a>
            </div>

            <div className="hero-note">
              <span>✓</span> Simple
              <span>✓</span> Smart
              <span>✓</span> Fast
            </div>
          </div>

          <div className="hero-visual">
            <div className="visual-circle"></div>
            <div className="fruit fruit-apple">🍎</div>
            <div className="fruit fruit-orange">🍊</div>
            <div className="fruit fruit-avocado">🥑</div>
            <div className="fruit fruit-banana">🍌</div>
            <div className="floating-tag">
              <span className="tag-check">✓</span>
              <div>
                <strong>Freshness check</strong>
                <small>AI analysis ready</small>
              </div>
            </div>
            <div className="visual-caption">
              A smarter way to check freshness.
            </div>
          </div>
        </section>

        <section className="scanner-section" id="scanner">
          <div className="section-heading">
            <span className="eyebrow">TRY IT YOURSELF</span>
            <h2>Let's check your fruit.</h2>
            <p>Upload a clear photo to get started.</p>
          </div>

          <div className="scanner-card">
            <div
              className={`upload-area ${isDragging ? "dragging" : ""}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              {preview ? (
                <div className="preview-container">
                  <img
                    src={preview}
                    alt="Selected fruit"
                    className="preview-image"
                  />
                  <button className="remove-image" onClick={reset}>
                    ×
                  </button>
                  <div className="preview-label">
                    Image ready to analyze
                  </div>
                </div>
              ) : (
                <>
                  <div className="upload-icon">↑</div>
                  <h3>Drop your image here</h3>
                  <p>or browse files from your device</p>

                  <label className="browse-button">
                    Browse image
                    <input
                      type="file"
                      accept=".jpg,.jpeg,.png,.bmp,.webp"
                      hidden
                      onChange={(e) => handleFile(e.target.files[0])}
                    />
                  </label>

                  <small>
                    Supported: JPG, JPEG, PNG, BMP, WEBP · Max 10 MB
                  </small>
                </>
              )}
            </div>

            {error && <p className="error-message">{error}</p>}

            <button
              className="analyze-button"
              onClick={analyzeImage}
              disabled={!image || loading}
            >
              {loading ? "Analyzing your image..." : "Analyze freshness →"}
            </button>

            {loading && <div className="loading-line"></div>}

            {result && (
              <Result
                result={result}
                image={preview}
                onReset={reset}
              />
            )}
          </div>
        </section>

        <section className="steps-section" id="how-it-works">
          <div className="section-heading">
            <span className="eyebrow">SIMPLE PROCESS</span>
            <h2>Freshness in 3 simple steps.</h2>
            <p>Smart technology. Simple experience.</p>
          </div>

          <div className="steps-grid">
            <div className="step-card">
              <span className="step-number">01</span>
              <div className="step-icon">📷</div>
              <h3>Upload</h3>
              <p>Choose a photo of the fruit you want to check.</p>
            </div>

            <div className="step-card">
              <span className="step-number">02</span>
              <div className="step-icon">✳</div>
              <h3>Analyze</h3>
              <p>Our AI model examines the fruit and its freshness.</p>
            </div>

            <div className="step-card">
              <span className="step-number">03</span>
              <div className="step-icon">✓</div>
              <h3>Discover</h3>
              <p>Get the fruit type and freshness prediction.</p>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <a className="brand" href="#home">
          <span className="brand-icon">✳</span>
          Fresh<span>Scan</span>
        </a>
        <p>Smart insights for fresher choices.</p>
        <small>© 2026 FreshScan · Graduation Project</small>
      </footer>
    </div>
  );
}

export default Home;
