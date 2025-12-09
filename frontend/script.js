const imageInput = document.getElementById("image-input");
const generateBtn = document.getElementById("generate-btn");
const statusDiv = document.getElementById("status");
const captionSpan = document.getElementById("caption");
const hashtagsSpan = document.getElementById("hashtags");

generateBtn.addEventListener("click", async () => {
  const file = imageInput.files[0];
  if (!file) {
    alert("Please choose an image first.");
    return;
  }

  const formData = new FormData();
  // IMPORTANT: this field name must stay "image"
  // to match your FastAPI endpoint: async def generate(image: UploadFile = File(...))
  formData.append("image", file);

  generateBtn.disabled = true;
  statusDiv.textContent = "Generating caption and hashtags…";

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      body: formData,
    });


    if (!res.ok) {
      statusDiv.textContent = `Error from backend: ${res.status} ${res.statusText}`;
      return;
    }

    const data = await res.json();

    captionSpan.textContent = data.caption || "";
    hashtagsSpan.textContent = Array.isArray(data.hashtags)
      ? data.hashtags.join(" ")
      : data.hashtags || "";

    statusDiv.textContent = "Done.";
  } catch (err) {
    console.error(err);
    statusDiv.textContent = "Error (see console)";
  } finally {
    generateBtn.disabled = false;
  }
});
