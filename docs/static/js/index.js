(function () {
  // A button that opens a list of links. The browser opens and closes it (it
  // is a details element); this adds closing with Escape, with a click
  // elsewhere and when the focus moves on, and the arrow keys for the links.
  document.querySelectorAll("details.link-menu").forEach(function (menu) {
    const button = menu.querySelector("summary");
    const links = Array.from(menu.querySelectorAll("a"));

    document.addEventListener("pointerdown", function (event) {
      if (!menu.contains(event.target)) menu.open = false;
    });
    menu.addEventListener("focusout", function (event) {
      if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
    });
    links.forEach(function (link) {
      link.addEventListener("click", function () {
        menu.open = false;
      });
    });

    menu.addEventListener("keydown", function (event) {
      if (event.key === "Escape") {
        if (!menu.open) return;
        menu.open = false;
        button.focus();
        return;
      }
      const at = links.indexOf(document.activeElement);
      const target = {
        ArrowDown: (at + 1) % links.length,
        ArrowUp: (Math.max(at, 0) + links.length - 1) % links.length,
        Home: at < 0 ? undefined : 0,
        End: at < 0 ? undefined : links.length - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      menu.open = true;
      links[target].focus();
    });
  });

  // Rows of tabs. Each shows one of its panels at a time; the arrow keys move
  // between the tabs. Without this script the panels follow one another.
  document.querySelectorAll("[data-switch]").forEach(function (group) {
    const list = group.querySelector('[role="tablist"]');
    const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
    const panels = tabs.map(function (tab) {
      return document.getElementById(tab.getAttribute("aria-controls"));
    });
    let current = 0;

    function show(index) {
      tabs.forEach(function (tab, i) {
        tab.setAttribute("aria-selected", String(i === index));
        tab.tabIndex = i === index ? 0 : -1;
        panels[i].hidden = i !== index;
      });
      panels[index].dataset.from = index < current ? "left" : "right";
      current = index;
    }

    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () {
        if (i !== current) show(i);
      });
      tab.addEventListener("keydown", function (event) {
        const target = {
          ArrowRight: (i + 1) % tabs.length,
          ArrowLeft: (i + tabs.length - 1) % tabs.length,
          Home: 0,
          End: tabs.length - 1,
        }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        show(target);
        tabs[target].focus();
      });
    });

    tabs.forEach(function (tab, i) {
      tab.tabIndex = i === 0 ? 0 : -1;
      panels[i].hidden = i !== 0;
    });
    list.hidden = false;
    group.classList.add("is-on");
  });

  // The Atlas is a 3D scene on another site. It is loaded only when the visitor
  // asks for it, so the page stays light and scrolling is never captured by
  // accident.
  const frame = document.getElementById("atlas-frame");
  const launch = document.getElementById("atlas-launch");
  const close = document.getElementById("atlas-close");
  if (frame && launch && close) {
    const preview = Array.from(frame.children);

    launch.addEventListener("click", function () {
      const atlas = document.createElement("iframe");
      atlas.src = frame.dataset.src;
      atlas.title = "Model Provenance Atlas";
      atlas.allow = "fullscreen";
      atlas.referrerPolicy = "no-referrer";
      preview.forEach(function (node) {
        node.hidden = true;
      });
      frame.appendChild(atlas);
      close.hidden = false;
      close.focus();
    });

    close.addEventListener("click", function () {
      const atlas = frame.querySelector("iframe");
      if (atlas) atlas.remove();
      preview.forEach(function (node) {
        node.hidden = false;
      });
      close.hidden = true;
      launch.focus();
    });
  }

  const copy = document.getElementById("copy-bibtex");
  const label = document.getElementById("copy-bibtex-label");
  const entry = document.getElementById("bibtex");
  if (copy && label && entry && navigator.clipboard) {
    copy.addEventListener("click", function () {
      navigator.clipboard.writeText(entry.textContent).then(function () {
        label.textContent = "Copied";
        window.setTimeout(function () {
          label.textContent = "Copy";
        }, 1600);
      });
    });
  } else if (copy) {
    copy.hidden = true;
  }
})();
