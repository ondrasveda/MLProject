const form = document.querySelector("#predict-form");
const prediction = document.querySelector("#prediction");
const copy = document.querySelector("#prediction-copy");
const probabilityList = document.querySelector("#probability-list");
const genreFilter = document.querySelector("#genre-filter");
const clearGenres = document.querySelector("#clear-genres");
const submitButton = form.querySelector("button[type=\"submit\"]");

function selectedValues(name) {
  return Array.from(document.querySelectorAll(`input[name="${name}"]:checked`))
    .map((input) => input.value);
}

genreFilter.addEventListener("input", () => {
  const query = genreFilter.value.trim().toLowerCase();
  document.querySelectorAll(".genre-chip").forEach((chip) => {
    const visible = chip.dataset.genre.includes(query);
    chip.style.display = visible ? "inline-flex" : "none";
  });
});

clearGenres.addEventListener("click", () => {
  document.querySelectorAll('input[name="genre"]').forEach((input) => {
    input.checked = false;
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const genres = selectedValues("genre");
  const platforms = selectedValues("platform");

  if (!genres.length) {
    copy.textContent = "Vyber alespoň jeden žánr.";
    return;
  }

  if (!platforms.length) {
    copy.textContent = "Vyber alespoň jednu platformu.";
    return;
  }

  const payload = {
    languages: Number.parseInt(document.querySelector("#languages").value || "0", 10),
    multiplayer: document.querySelector("#multiplayer").checked,
    bigDev: document.querySelector("#big-dev").checked,
    genres,
    platforms,
  };

  prediction.textContent = "Počítám...";
  copy.textContent = "Model porovnává vstup s kategoriemi popularity.";
  submitButton.disabled = true;
  submitButton.textContent = "Počítám predikci...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok || data.error) {
      throw new Error(data.error || "Predikce selhala.");
    }

    prediction.textContent = data.category.label;
    copy.textContent = `${data.category.range}. ${data.category.description}`;

    probabilityList.innerHTML = data.probabilities.map((row) => `
      <div class="probability-row">
        <header>
          <span>${row.label}</span>
          <strong>${row.percent} %</strong>
        </header>
        <div class="bar"><span style="width: ${row.percent}%"></span></div>
        <p>${row.range}</p>
      </div>
    `).join("");
  } catch (error) {
    prediction.textContent = "Chyba";
    copy.textContent = error.message;
    probabilityList.innerHTML = `
      <div class="empty-state">
        Zkontroluj, že je natrénovaný aktuální model a že běží nová verze serveru.
      </div>
    `;
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Spočítat predikci";
  }
});
