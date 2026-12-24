// Draws the map once, then only updates each box, so a click is never lost to a redraw.
const SVG = "http://www.w3.org/2000/svg";

function build(map, data, open) {
  const across = (x) => `${(x / data.width) * 100}%`;
  const down = (y) => `${(y / data.height) * 100}%`;

  for (const lane of data.lanes) {
    const element = document.createElement("div");
    element.className = "lane";
    element.style.top = down(lane.top);
    element.style.height = down(lane.bottom - lane.top);
    const title = document.createElement("span");
    title.textContent = lane.title;
    element.append(title);
    map.append(element);
  }

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  map.append(svg);
  for (const ends of data.lines) {
    const line = document.createElementNS(SVG, "line");
    for (const [name, value] of Object.entries(ends)) line.setAttribute(name, value);
    svg.append(line);
    const head = document.createElement("div");
    head.className = "head";
    head.style.left = across(ends.x2);
    head.style.top = down(ends.y2);
    map.append(head);
  }

  for (const box of data.boxes) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.id = box.id;
    button.style.left = across(box.x);
    button.style.width = across(box.width);
    button.style.top = down(box.y);
    button.style.height = down(box.height);
    const label = document.createElement("span");
    label.textContent = box.label;
    button.append(label, document.createElement("small"));
    button.onclick = () => open(box.id);
    map.append(button);
  }
}

export default function ({ parentElement, data, setTriggerValue }) {
  const map = parentElement.querySelector(".map");
  if (!map.childElementCount) build(map, data, (id) => setTriggerValue("open", id));
  for (const box of data.boxes) {
    const button = map.querySelector(`[data-id="${box.id}"]`);
    button.className = `box ${box.state}`;
    button.querySelector("small").textContent = box.note;
    button.title = [box.help, box.detail, "Click for details."].filter(Boolean).join("\n");
  }
}
