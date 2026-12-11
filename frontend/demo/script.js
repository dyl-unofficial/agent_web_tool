document.addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector("#period");
  const bars = [...document.querySelectorAll(".bars i")];
  const chart = document.querySelector(".chart-body");
  const current = bars.map(bar => bar.style.getPropertyValue("--amount"));
  const previous = ["55%", "48%", "68%", "53%", "73%", "78%", "50%"];

  button.addEventListener("click", () => {
    const showPrevious = button.getAttribute("aria-pressed") === "false";
    button.setAttribute("aria-pressed", String(showPrevious));
    button.textContent = showPrevious ? "Tuần trước" : "Tuần này";
    chart.setAttribute("aria-label", `Biểu đồ doanh thu ${showPrevious ? "tuần trước" : "tuần này"}`);
    bars.forEach((bar, index) => {
      bar.style.setProperty("--amount", (showPrevious ? previous : current)[index]);
    });
  });
});
