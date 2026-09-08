const stages = [
  {
    label: "STEP 01 · INPUT",
    button: "Next: turn words into numbers",
    html: `<article class="article-card"><small>RAW BBC ARTICLE</small><h3>Clean energy investment lifts UK manufacturing</h3><p>New investment in renewable power is helping manufacturers cut carbon emissions, while energy firms plan further expansion...</p></article>`
  },
  {
    label: "STEP 02 · TF–IDF VECTOR",
    button: "Next: ask the models",
    html: `<div class="vector-view" aria-label="Important word weights"><div><i style="--v:80"></i><span>energy · .80</span></div><div><i style="--v:67"></i><span>investment · .67</span></div><div><i style="--v:91"></i><span>manufacturing · .91</span></div><div><i style="--v:55"></i><span>emissions · .55</span></div><div><i style="--v:26"></i><span>helping · .26</span></div></div>`
  },
  {
    label: "STEP 03 · ANALYSIS",
    button: "Next: see the final row",
    html: `<div class="analysis-view"><div class="analysis-row"><span>Topic classifier compares learned patterns</span><b>BUSINESS</b></div><div class="analysis-row"><span>spaCy finds organization names</span><b>ENERGY FIRMS</b></div><div class="analysis-row"><span>VADER weighs emotional language</span><b>+ 0.64</b></div><div class="analysis-row"><span>Cosine similarity compares eco terms</span><b>0.41</b></div></div>`
  },
  {
    label: "STEP 04 · OUTPUT ROW",
    button: "Start again",
    html: `<div class="result-view"><div><small>TOPIC</small><b>Business</b></div><div><small>SENTIMENT</small><b>Positive · +0.64</b></div><div><small>ORGANIZATION</small><b>Energy firms</b></div><div><small>ECO SIMILARITY</small><b>0.41 · review</b></div></div>`
  }
];

let currentStage = 0;
const content = document.querySelector("#outputContent");
const stepLabel = document.querySelector("#outputStep");
const nextButton = document.querySelector("#nextStage");
const stageButtons = [...document.querySelectorAll(".stage")];

function showStage(index) {
  currentStage = index;
  const stage = stages[index];
  stepLabel.textContent = stage.label;
  content.innerHTML = stage.html;
  nextButton.innerHTML = `${stage.button} <span>→</span>`;
  stageButtons.forEach((button, i) => {
    button.classList.toggle("active", i === index);
    button.setAttribute("aria-selected", String(i === index));
  });
}

stageButtons.forEach(button => button.addEventListener("click", () => showStage(Number(button.dataset.stage))));
nextButton.addEventListener("click", () => showStage((currentStage + 1) % stages.length));
showStage(0);

const observer = new IntersectionObserver(entries => {
  entries.forEach(entry => {
    if (entry.isIntersecting) {
      entry.target.classList.add("visible");
      observer.unobserve(entry.target);
    }
  });
}, { threshold: 0.12 });
document.querySelectorAll(".reveal").forEach(element => observer.observe(element));
