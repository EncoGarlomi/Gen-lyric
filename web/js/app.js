const seedInput = document.querySelector("#seed");
const lengthInput = document.querySelector("#length");
const temperatureInput = document.querySelector("#temperature");
const lengthValue = document.querySelector("#lengthValue");
const temperatureValue = document.querySelector("#temperatureValue");
const generateButton = document.querySelector("#generate");
const poemOutput = document.querySelector("#poem");
const statusOutput = document.querySelector("#status");

let model = null;
let vocabulary = null;
let charToIndex = null;
let indexToChar = null;
let previousPoem = "";

const fallbackLines = [
  "тиха ніч розсипає зорі над річкою",
  "вітер несе тепло крізь сад і поля",
  "я слухаю світло в старому вікні",
  "серед трави прокидається ранкова мрія",
  "місяць пливе мов човен у прозорій синяві",
  "серце тримає теплий світанок",
  "дощ торкається долонь і перетворюється на пісню",
  "далеко в гаю спить прозора дорога",
  "кожна зірка пам'ятає наші імена",
  "надія відкриває двері у новий день"
];

lengthInput.addEventListener("input", () => {
  lengthValue.value = lengthInput.value;
});

temperatureInput.addEventListener("input", () => {
  temperatureValue.value = Number(temperatureInput.value).toFixed(1);
});

async function loadModel() {
  try {
    model = await tf.loadLayersModel(
      `./model/model.json?v=${Date.now()}`,
      { requestInit: { cache: "no-store" } }
    );
    const response = await fetch(`./model/vocabulary.json?v=${Date.now()}`, {
      cache: "no-store"
    });
    if (!response.ok) throw new Error("vocabulary.json не знайдено");
    vocabulary = await response.json();
    charToIndex = Object.fromEntries(vocabulary.map((char, index) => [char, index]));
    indexToChar = vocabulary;
    statusOutput.textContent = "Модель завантажено. Можна створювати вірш.";
  } catch (error) {
    console.warn(error);
    statusOutput.textContent = `Не вдалося завантажити модель: ${error.message}. Працює резервний генератор.`;
  }
}

function sample(logits, temperature) {
  const candidates = Array.from(logits, (value, index) => ({
    index,
    logit: value / temperature
  }))
    .sort((a, b) => b.logit - a.logit)
    .slice(0, 6);
  const maximum = candidates[0].logit;
  const weights = candidates.map(({ logit }) => Math.exp(logit - maximum));
  const total = weights.reduce((sum, value) => sum + value, 0);
  let choice = Math.random() * total;
  for (let i = 0; i < candidates.length; i += 1) {
    choice -= weights[i];
    if (choice <= 0) return candidates[i].index;
  }
  return candidates[candidates.length - 1].index;
}

async function generateWithModel(seed, length, temperature) {
  let text = seed.toLowerCase();
  const sequenceLength = model.inputs[0].shape[1];

  for (let i = 0; i < length; i += 1) {
    const padded = text.slice(-sequenceLength).padStart(sequenceLength, " ");
    const indices = Array.from(padded, (char) => charToIndex[char] ?? 0);
    const input = tf.tensor2d([indices], [1, sequenceLength], "int32");
    const prediction = model.predict(input);
    input.dispose();
    const logits = await prediction.data();
    prediction.dispose();
    const nextIndex = sample(logits, temperature);
    text += indexToChar[nextIndex];
  }
  return text;
}

function generateFallback(seed, length) {
  const normalized = seed.trim() || "тиха мрія";
  const lines = [`${normalized},`];
  let remaining = length;
  const availableLines = [...fallbackLines];

  while (remaining > 0) {
    const index = Math.floor(Math.random() * availableLines.length);
    const [line] = availableLines.splice(index, 1);
    lines.push(line);
    remaining -= line.length;
    if (availableLines.length === 0) availableLines.push(...fallbackLines);
  }
  let poem = lines.join("\n");
  if (poem === previousPoem) {
    poem = `${normalized},\n${[...fallbackLines].reverse().join("\n")}`;
  }
  previousPoem = poem;
  return poem;
}

generateButton.addEventListener("click", async () => {
  generateButton.disabled = true;
  poemOutput.textContent = "Складання рядків…";
  const seed = seedInput.value.trim();
  const length = Number(lengthInput.value);
  const temperature = Number(temperatureInput.value);

  try {
    let poem = model
      ? await generateWithModel(seed, length, temperature)
      : generateFallback(seed, length);
    if (model && poem === previousPoem) {
      poem = await generateWithModel(seed, length, Math.min(1.5, temperature + 0.4));
      if (poem === previousPoem) poem = generateFallback(seed, length);
    }
    poemOutput.textContent = poem;
    previousPoem = poem;
  } catch (error) {
    console.error(error);
    statusOutput.textContent = "Сталася помилка моделі — показано резервний текст.";
    poemOutput.textContent = generateFallback(seed, length);
  } finally {
    generateButton.disabled = false;
  }
});

loadModel();
