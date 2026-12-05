import { useEffect, useRef, useState } from "react";
import {
  ScanSearch,
  Upload,
  ImagePlus,
  X,
  Sparkles,
  ArrowRight,
  Package,
  BrainCircuit,
  Layers3,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
  RotateCcw,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";
const USD_TO_INR = 89;

function App() {
  const [text, setText] = useState("");
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [demoProducts, setDemoProducts] = useState([]);
  const [selectedDemoId, setSelectedDemoId] = useState("");
  const [selectedDemo, setSelectedDemo] = useState(null);

  const fileInputRef = useRef(null);

  useEffect(() => {
    async function loadDemoProducts() {
      try {
        const response = await fetch("/demo_data/demo_products.json");

        if (!response.ok) {
          throw new Error("Could not load demo products.");
        }

        const products = await response.json();
        setDemoProducts(products);
      } catch (err) {
        console.error("Demo product loading error:", err);
      }
    }

    loadDemoProducts();
  }, []);

  async function handleDemoSelect(e) {
    const id = e.target.value;
    setSelectedDemoId(id);

    if (!id) {
      setSelectedDemo(null);
      return;
    }

    const product = demoProducts.find((item) => item.id === id);
    setSelectedDemo(product || null);

    if (!product) return;

    try {
      setText(product.text);

      const response = await fetch(product.image_path);

      if (!response.ok) {
        throw new Error("Could not load the product image.");
      }

      const blob = await response.blob();

      const file = new File([blob], `${product.id}.jpg`, {
        type: blob.type || "image/jpeg",
      });

      handleImage(file);
    } catch (err) {
      setError(`Could not load demo product: ${err.message}`);
    }
  }

  function handleImage(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please upload a valid image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image must be smaller than 10 MB.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
  }

  function removeImage() {
    if (preview) URL.revokeObjectURL(preview);

    setImage(null);
    setPreview(null);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function handlePredict(e) {
    e.preventDefault();

    if (!text.trim()) {
      setError("Please enter a product description.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();

      formData.append("text", text);

      if (image) {
        formData.append("image", image);
      }

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);

      setHistory((previous) => [
        {
          id: Date.now(),
          description: text,
          predictedPrice: Number(data.predicted_price),
          currency: data.currency,
          timestamp: new Date().toLocaleString(),
        },
        ...previous,
      ].slice(0, 10));
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to the backend. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function resetForm() {
    setText("");
    removeImage();
    setResult(null);
    setError("");
    setSelectedDemo(null);
    setSelectedDemoId("");
  }

  return (
    <div className="min-h-screen bg-slate-50">

      {/* NAVBAR */}
      <nav className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">

          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-600 text-white">
              <ScanSearch size={24} />
            </div>

            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                PriceVision <span className="text-indigo-600">AI</span>
              </h1>
              <p className="text-[10px] font-semibold tracking-[2px] text-slate-400">
                MULTIMODAL PRICE INTELLIGENCE
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-2">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            <span className="text-xs font-semibold text-emerald-700">
              V3 MODEL
            </span>
          </div>

        </div>
      </nav>


      {/* MAIN CONTENT */}
      <main className="mx-auto max-w-7xl px-6 py-12">

        {/* HEADER */}
        <div className="mb-10 text-center">

          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-indigo-100 bg-indigo-50 px-4 py-2 text-xs font-semibold text-indigo-700">
            <Sparkles size={14} />
            AI-POWERED PRICE ESTIMATION
          </div>

          <h2 className="text-4xl font-bold tracking-tight text-slate-900 md:text-5xl">
            Product Price Predictor
          </h2>

          <p className="mx-auto mt-4 max-w-2xl text-sm leading-7 text-slate-500 md:text-base">
            Estimate grocery product prices using multimodal machine learning.
            Enter product details and upload an image to generate a prediction.
          </p>

        </div>


        {/* DASHBOARD GRID */}
        <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-5">

          {/* INPUT SECTION */}
          <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm lg:col-span-3">

            <div className="mb-6 flex items-center justify-between">

              <div>
                <h3 className="text-lg font-bold text-slate-900">
                  Product Information
                </h3>

                <p className="mt-1 text-sm text-slate-500">
                  Provide the product description and image.
                </p>
              </div>

              <div className="rounded-xl bg-indigo-50 p-3 text-indigo-600">
                <Package size={22} />
              </div>

            </div>


            <form onSubmit={handlePredict} className="space-y-6">
              {/* DEMO PRODUCT SELECTOR */}
              <div>
                <label className="mb-2 block text-sm font-semibold text-slate-700">
                  Try a Sample Product
                </label>

                <select
                  value={selectedDemoId}
                  onChange={handleDemoSelect}
                  className="w-full rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-700 outline-none focus:border-indigo-400 focus:bg-white focus:ring-4 focus:ring-indigo-50"
                >
                  <option value="">Choose a demo product...</option>

                  {demoProducts.map((product) => (
                    <option key={product.id} value={product.id}>
                      {product.text.slice(0, 90)}
                    </option>
                  ))}
                </select>

                <p className="mt-2 text-xs text-slate-400">
                  Select a sample to automatically load its description and image.
                </p>
              </div>

              {/* DESCRIPTION */}
              <div>
                <label className="mb-2 block text-sm font-semibold text-slate-700">
                  Product Description
                  <span className="ml-1 text-red-500">*</span>
                </label>

                <textarea
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value);
                    setResult(null);
                    setSelectedDemo(null);
                    setSelectedDemoId("");
                  }}
                  placeholder="Example: Organic coffee beans, medium roast, 12 oz package..."
                  rows={7}
                  className="w-full resize-y rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm leading-6 text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-indigo-400 focus:bg-white focus:ring-4 focus:ring-indigo-50"
                  required
                />

                <div className="mt-2 flex justify-between text-xs text-slate-400">
                  <span>Include brand, quantity, packaging and features.</span>
                  <span>{text.length} characters</span>
                </div>
              </div>


              {/* IMAGE UPLOAD */}
              <div>
                <label className="mb-2 block text-sm font-semibold text-slate-700">
                  Product Image
                  <span className="ml-1 font-normal text-slate-400">
                    (Optional)
                  </span>
                </label>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => handleImage(e.target.files?.[0])}
                />

                {!preview ? (

                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      handleImage(e.dataTransfer.files?.[0]);
                    }}
                    className="flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 px-6 py-10 transition hover:border-indigo-400 hover:bg-indigo-50/40"
                  >
                    <div className="mb-3 rounded-full bg-indigo-100 p-4 text-indigo-600">
                      <ImagePlus size={27} />
                    </div>

                    <p className="text-sm font-semibold text-slate-700">
                      Click to upload or drag and drop
                    </p>

                    <p className="mt-2 text-xs text-slate-400">
                      PNG, JPG, JPEG or WEBP · Maximum 10 MB
                    </p>
                  </button>

                ) : (

                  <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-50 p-3">

                    <img
                      src={preview}
                      alt="Product preview"
                      className="mx-auto h-56 max-w-full rounded-lg object-contain"
                    />

                    <button
                      type="button"
                      onClick={removeImage}
                      className="absolute right-5 top-5 rounded-full bg-white p-2 text-slate-600 shadow-md transition hover:bg-red-50 hover:text-red-600"
                      aria-label="Remove image"
                    >
                      <X size={18} />
                    </button>

                    <p className="mt-3 truncate text-center text-xs text-slate-500">
                      {image?.name}
                    </p>

                  </div>

                )}
              </div>


              {/* ERROR */}
              {error && (
                <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
                  <AlertCircle size={19} className="mt-0.5 shrink-0" />
                  <span>{error}</span>
                </div>
              )}


              {/* BUTTONS */}
              <div className="flex flex-col gap-3 sm:flex-row">

                <button
                  type="submit"
                  disabled={loading || !text.trim()}
                  className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-4 text-sm font-bold text-white shadow-lg shadow-indigo-200 transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {loading ? (
                    <>
                      <LoaderCircle className="animate-spin" size={19} />
                      Analyzing Product...
                    </>
                  ) : (
                    <>
                      <Sparkles size={18} />
                      Predict Product Price
                      <ArrowRight size={18} />
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={resetForm}
                  className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 px-5 py-4 text-sm font-semibold text-slate-600 transition hover:bg-slate-50"
                >
                  <RotateCcw size={16} />
                  Reset
                </button>

              </div>

            </form>
          </section>


          {/* RESULTS SECTION */}
          <section className="space-y-5 lg:col-span-2">

            {/* PREDICTION CARD */}
            <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">

              <div className="border-b border-slate-100 px-6 py-5">
                <h3 className="font-bold text-slate-900">
                  Prediction Result
                </h3>

                <p className="mt-1 text-sm text-slate-500">
                  Your model's estimated product price.
                </p>
              </div>

              <div className="p-6">

                {result ? (

                  <div className="py-4 text-center">

                    <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-emerald-100 text-emerald-600">
                      <CheckCircle2 size={30} />
                    </div>

                    <p className="text-xs font-bold tracking-widest text-slate-400">
                      ESTIMATED PRICE
                    </p>

                    <h2 className="mt-3 text-5xl font-extrabold tracking-tight text-indigo-600">
                      ${Number(result.predicted_price).toFixed(2)}
                    </h2>

                    <p className="mt-2 text-lg font-semibold text-slate-600">
                      ₹{(Number(result.predicted_price) * USD_TO_INR).toFixed(2)} INR
                    </p>

                    <p className="mt-3 text-sm text-slate-500">
                      Currency: USD / INR (approx.)
                    </p>

                    {(selectedDemo || result.comparison_price !== undefined) && (
                      <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-4 text-left">
                        <h4 className="mb-4 text-sm font-bold text-slate-800">
                          Prediction Accuracy Comparison
                        </h4>

                        <div className="space-y-3 text-sm">
                          <div className="flex justify-between gap-3">
                            <span className="text-slate-500">Original dataset price</span>
                            <div className="text-right">
                              <p className="font-semibold text-slate-800">
                                ${Number((selectedDemo
                                  ? Number(selectedDemo.actual_price)
                                  : Number(result.comparison_price))).toFixed(2)}
                              </p>
                              <p className="mt-1 text-xs text-slate-500">
                                ₹{(Number((selectedDemo
                                  ? Number(selectedDemo.actual_price)
                                  : Number(result.comparison_price))) * USD_TO_INR).toFixed(2)} INR
                              </p>
                            </div>
                          </div>

                          <div className="flex justify-between gap-3">
                            <span className="text-slate-500">Model prediction</span>
                            <div className="text-right">
                              <p className="font-semibold text-indigo-600">
                                ${Number(result.predicted_price).toFixed(2)}
                              </p>
                              <p className="mt-1 text-xs text-slate-500">
                                ₹{(Number(result.predicted_price) * USD_TO_INR).toFixed(2)} INR
                              </p>
                            </div>
                          </div>

                          <div className="border-t border-slate-200 pt-3">
                            <div className="flex justify-between gap-3">
                              <span className="text-slate-500">Absolute error</span>
                              <div className="text-right">
                                <p className="font-bold text-slate-800">
                                  ${Math.abs(
                                    Number(result.predicted_price) -
                                    Number((selectedDemo
                                      ? Number(selectedDemo.actual_price)
                                      : Number(result.comparison_price)))
                                  ).toFixed(2)}
                                </p>

                                <p className="mt-1 text-xs text-slate-500">
                                  ₹{(
                                    Math.abs(
                                      Number(result.predicted_price) -
                                      Number((selectedDemo
                                        ? Number(selectedDemo.actual_price)
                                        : Number(result.comparison_price)))
                                    ) * USD_TO_INR
                                  ).toFixed(2)} INR
                                </p>
                              </div>
                            </div>

                            <div className="mt-2 flex justify-between gap-3">
                              <span className="text-slate-500">Percentage error</span>
                              <span className="font-bold text-slate-800">
                                {(
                                  Math.abs(
                                    Number(result.predicted_price) -
                                    Number((selectedDemo
                                      ? Number(selectedDemo.actual_price)
                                      : Number(result.comparison_price)))
                                  ) / Number((selectedDemo
                                    ? Number(selectedDemo.actual_price)
                                    : Number(result.comparison_price))) * 100
                                ).toFixed(2)}%
                              </span>
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    <div className="mt-6 rounded-xl bg-emerald-50 p-4 text-sm font-medium text-emerald-700">
                      Prediction generated successfully.
                    </div>

                  </div>

                ) : (

                  <div className="py-10 text-center">

                    <div className="mx-auto mb-5 flex h-20 w-20 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-400">
                      <ScanSearch size={37} />
                    </div>

                    <h4 className="font-semibold text-slate-700">
                      Waiting for product
                    </h4>

                    <p className="mx-auto mt-2 max-w-xs text-sm leading-6 text-slate-400">
                      Enter product details and click Predict Product Price
                      to see the estimated price here.
                    </p>

                  </div>

                )}

              </div>

              {result && (
                <div className="grid grid-cols-2 border-t border-slate-100 bg-slate-50">

                  <div className="border-r border-slate-200 p-4 text-center">
                    <p className="text-xs text-slate-400">MODEL VERSION</p>
                    <p className="mt-1 font-bold text-slate-800">
                      {result.model_version}
                    </p>
                  </div>

                  <div className="p-4 text-center">
                    <p className="text-xs text-slate-400">FEATURES USED</p>
                    <p className="mt-1 font-bold text-slate-800">
                      {result.feature_count}
                    </p>
                  </div>

                </div>
              )}

            </div>


            {/* MODEL INFORMATION */}
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

              <div className="mb-5 flex items-center gap-3">
                <div className="rounded-xl bg-indigo-50 p-3 text-indigo-600">
                  <BrainCircuit size={22} />
                </div>

                <div>
                  <h3 className="font-bold text-slate-900">
                    Model Architecture
                  </h3>
                  <p className="text-xs text-slate-400">
                    Multimodal ML pipeline
                  </p>
                </div>
              </div>

              <div className="space-y-4">

                {[
                  {
                    name: "TF-IDF + SVD",
                    detail: "256 features",
                    icon: Layers3,
                  },
                  {
                    name: "SentenceTransformer",
                    detail: "MiniLM · 384 features",
                    icon: BrainCircuit,
                  },
                  {
                    name: "EfficientNetB0",
                    detail: "Image · 1280 features",
                    icon: ImagePlus,
                  },
                ].map((item) => {
                  const Icon = item.icon;

                  return (
                    <div
                      key={item.name}
                      className="flex items-center justify-between gap-3"
                    >
                      <div className="flex items-center gap-3">
                        <Icon size={17} className="text-indigo-500" />
                        <span className="text-sm font-medium text-slate-700">
                          {item.name}
                        </span>
                      </div>

                      <span className="text-xs text-slate-400">
                        {item.detail}
                      </span>
                    </div>
                  );
                })}

              </div>

              <div className="mt-5 rounded-xl bg-indigo-50 p-4">
                <div className="flex justify-between text-sm">
                  <span className="font-semibold text-indigo-900">
                    Total feature dimensions
                  </span>
                  <span className="font-bold text-indigo-700">
                    1,920
                  </span>
                </div>
              </div>

            </div>


            {/* NOTE */}
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
              <p className="text-xs leading-5 text-amber-800">
                <strong>Note:</strong> Predictions are machine learning
                estimates, not guaranteed market prices. The model was
                trained on grocery product data.
              </p>
            </div>

          </section>

        </div>


        {/* PREDICTION HISTORY */}
        <section className="mt-8 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">

          <div className="mb-6 flex items-center justify-between">
            <div>
              <h3 className="text-lg font-bold text-slate-900">
                Prediction History
              </h3>
              <p className="mt-1 text-sm text-slate-500">
                Your latest product price predictions.
              </p>
            </div>

            {history.length > 0 && (
              <button
                onClick={() => setHistory([])}
                className="text-sm font-semibold text-red-500 hover:text-red-700"
              >
                Clear history
              </button>
            )}
          </div>

          {history.length === 0 ? (
            <div className="rounded-xl bg-slate-50 py-10 text-center">
              <Package className="mx-auto mb-3 text-slate-400" size={30} />
              <p className="text-sm font-medium text-slate-600">
                No predictions yet
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Your completed predictions will appear here.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase text-slate-400">
                    <th className="pb-3 pr-4">Product description</th>
                    <th className="pb-3 pr-4">Predicted price</th>
                    <th className="pb-3">Time</th>
                  </tr>
                </thead>

                <tbody>
                  {history.map((item) => (
                    <tr key={item.id} className="border-b border-slate-100">
                      <td className="max-w-xs py-4 pr-4">
                        <p className="truncate font-medium text-slate-700">
                          {item.description}
                        </p>
                      </td>

                      <td className="whitespace-nowrap py-4 pr-4 font-bold text-indigo-600">
                        ${item.predictedPrice.toFixed(2)}
                      </td>

                      <td className="whitespace-nowrap py-4 text-xs text-slate-400">
                        {item.timestamp}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

        </section>



        {/* FOOTER */}
        <footer className="mt-14 border-t border-slate-200 pt-6 text-center">
          <p className="text-xs text-slate-400">
            PriceVision AI · Multimodal Product Price Prediction System · V3
          </p>
        </footer>

      </main>
    </div>
  );
}

export default App;
