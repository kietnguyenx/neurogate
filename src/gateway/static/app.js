/**
 * NeuroGate — Control Plane Dashboard Client (Phase 0 Bootstrap)
 */

async function loadHealth() {
  const dot = document.getElementById("healthDot");
  const text = document.getElementById("healthText");
  const table = document.getElementById("stationsTable");
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    dot.style.background = "var(--success)";
    text.textContent = `${data.service} v${data.version}`;
    const rows = Object.entries(data.stations || {}).map(
      ([k, v]) => `<div class="diag-row"><span class="diag-key">${k}</span><span class="diag-val mono">${v}</span></div>`
    );
    table.innerHTML = rows.join("");
  } catch (err) {
    dot.style.background = "var(--error)";
    text.textContent = `Offline (${err.message})`;
  }
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-view").forEach(v => v.classList.add("hidden"));
    document.getElementById(`view-${target}`).classList.remove("hidden");
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === target));
  });
});

loadHealth();
