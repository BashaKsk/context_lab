// Draws the map once, then only updates each box, so a click is never lost to a redraw.
const SVG = "http://www.w3.org/2000/svg";

function build(map, data, open) {
  const across = (x) => `${(x / data.width) * 100}%`;
  const down = (y) => `${(y / data.height) * 100}%`;
  const place = (element, { x, y, width, height }) => {
    element.style.left = across(x);
    element.style.width = across(width);
    element.style.top = down(y);
    element.style.height = down(height);
    map.append(element);
  };

  for (const group of data.groups) {
    const element = document.createElement("div");
    element.className = "group";
    const title = document.createElement("span");
    title.textContent = group.title;
    element.append(title);
    place(element, group);
  }

  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  map.append(svg);
  for (const ends of data.lines) {
    const line = document.createElementNS(SVG, "line");
    for (const name of ["x1", "y1", "x2", "y2"]) line.setAttribute(name, ends[name]);
    svg.append(line);
    const head = document.createElement("div");
    head.className = ends.down ? "head down" : "head";
    head.style.left = across(ends.x2);
    head.style.top = down(ends.y2);
    map.append(head);
  }

  const usage = document.createElement("div");
  usage.className = "usage";
  const bar = document.createElement("div");
  bar.className = "bar";
  usage.append(document.createElement("span"), bar);
  place(usage, data.usage);

  for (const box of data.boxes) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.id = box.id;
    if (box.color) button.style.setProperty("--block", box.color);
    const label = document.createElement("span");
    label.textContent = box.label;
    button.append(label, document.createElement("small"), document.createElement("em"));
    button.onclick = () => open(box.id);
    place(button, box);
  }
}

export default function ({ parentElement, data, setTriggerValue }) {
  const map = parentElement.querySelector(".map");
  if (!map.childElementCount) build(map, data, (id) => setTriggerValue("open", id));
  map.querySelector(".usage span").textContent = data.usage.text;
  map.querySelector(".usage .bar").replaceChildren(
    ...data.usage.parts.map(({ color, share }) => {
      const part = document.createElement("i");
      part.style.width = `${share * 100}%`;
      part.style.background = color;
      return part;
    }),
  );
  for (const box of data.boxes) {
    const button = map.querySelector(`[data-id="${box.id}"]`);
    button.className = `box ${box.color ? "block " : ""}${box.state}`;
    button.querySelector("small").textContent = box.note;
    button.querySelector("em").textContent = box.items;
    button.title = [box.help, box.detail, "Click for details."].filter(Boolean).join("\n");
  }
}
