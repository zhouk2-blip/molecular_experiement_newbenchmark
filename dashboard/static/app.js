"use strict";

const REFRESH_INTERVAL_MS = 2500;
const SVG_NS = "http://www.w3.org/2000/svg";
const STATUS_COLORS = {
  ok: "var(--blue)",
  running: "var(--phosphor)",
  buggy: "var(--red)",
  retryable: "var(--amber)",
  unknown: "var(--ink-faint)",
  root: "var(--ink-soft)",
};
const DEVICE_COLORS = {
  cpu: "var(--cyan)",
  cuda: "var(--violet)",
};
const { rankNodes } = window.HacoNodeSearch;

const state = {
  snapshot: null,
  selectedNodeId: null,
  collapsed: new Set(),
  refreshTimer: null,
  requestInFlight: false,
  transform: { x: 60, y: 40, scale: 1 },
  drag: null,
  layoutBounds: null,
  searchResults: [],
  activeSearchIndex: 0,
  searchOpen: false,
};

const elements = {
  runSelect: document.getElementById("run-select"),
  refreshButton: document.getElementById("refresh-button"),
  liveToggle: document.getElementById("live-toggle"),
  connectionDot: document.getElementById("connection-dot"),
  connectionLabel: document.getElementById("connection-label"),
  updatedAt: document.getElementById("updated-at"),
  metricBest: document.getElementById("metric-best"),
  metricBestNode: document.getElementById("metric-best-node"),
  metricNodes: document.getElementById("metric-nodes"),
  metricRunning: document.getElementById("metric-running"),
  metricLeases: document.getElementById("metric-leases"),
  metricCapacity: document.getElementById("metric-capacity"),
  metricIssues: document.getElementById("metric-issues"),
  metricIssueLevel: document.getElementById("metric-issue-level"),
  metricAlert: document.querySelector(".metric-alert"),
  treeStage: document.getElementById("tree-stage"),
  tree: document.getElementById("research-tree"),
  viewport: document.getElementById("tree-viewport"),
  links: document.getElementById("tree-links"),
  nodes: document.getElementById("tree-nodes"),
  treeEmpty: document.getElementById("tree-empty"),
  tooltip: document.getElementById("tree-tooltip"),
  fitButton: document.getElementById("fit-button"),
  expandButton: document.getElementById("expand-button"),
  nodeSearch: document.querySelector(".node-search"),
  nodeSearchInput: document.getElementById("node-search-input"),
  nodeSearchClear: document.getElementById("node-search-clear"),
  nodeSearchResults: document.getElementById("node-search-results"),
  nodeSearchStatus: document.getElementById("node-search-status"),
  inspectorEmpty: document.getElementById("inspector-empty"),
  inspectorContent: document.getElementById("inspector-content"),
  inspectorStatus: document.getElementById("inspector-status"),
  candidateOperator: document.getElementById("candidate-operator"),
  candidateId: document.getElementById("candidate-id"),
  candidateScore: document.getElementById("candidate-score"),
  candidateDevice: document.getElementById("candidate-device"),
  candidateParent: document.getElementById("candidate-parent"),
  candidateBranch: document.getElementById("candidate-branch"),
  candidateArtifact: document.getElementById("candidate-artifact"),
  candidateTrust: document.getElementById("candidate-trust"),
  candidatePair: document.getElementById("candidate-pair"),
  candidateReferences: document.getElementById("candidate-references"),
  candidateHypothesis: document.getElementById("candidate-hypothesis"),
  candidateFinding: document.getElementById("candidate-finding"),
  taskTableBody: document.getElementById("task-table-body"),
  candidateChecks: document.getElementById("candidate-checks"),
  candidateLog: document.getElementById("candidate-log"),
  resourcePools: document.getElementById("resource-pools"),
  slotGrid: document.getElementById("slot-grid"),
  findingsList: document.getElementById("findings-list"),
  findingCount: document.getElementById("finding-count"),
  eventsList: document.getElementById("events-list"),
  repoPath: document.getElementById("repo-path"),
};

function createSvg(tag, attributes = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attributes).forEach(([key, value]) => {
    node.setAttribute(key, String(value));
  });
  return node;
}

function escapeHtml(value) {
  return String(value ?? "").replace(
    /[&<>"']/g,
    (character) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;",
      })[character],
  );
}

function finiteNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatScore(value, digits = 4) {
  const number = finiteNumber(value);
  return number === null ? "—" : number.toFixed(digits);
}

function compactId(value) {
  if (!value || value === "root") return value || "—";
  return String(value).slice(0, 10);
}

function renderMethodReferences(references) {
  elements.candidateReferences.replaceChildren();
  if (!Array.isArray(references) || !references.length) {
    const item = document.createElement("li");
    item.className = "reference-empty";
    item.textContent = "Legacy node: no provenance recorded.";
    elements.candidateReferences.append(item);
    return;
  }

  references.forEach((reference) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const url = String(reference?.url || "");
    link.textContent = reference?.title || url || "Untitled reference";
    if (/^https?:\/\//i.test(url)) {
      link.href = url;
      link.target = "_blank";
      link.rel = "noreferrer";
    }
    item.append(link);

    const context = document.createElement("span");
    const kind = reference?.kind || "reference";
    const supports = reference?.supports || "method pair";
    context.textContent = `${kind} · supports ${supports}`;
    item.append(context);
    elements.candidateReferences.append(item);
  });
}

function setConnection(status, message) {
  elements.connectionDot.className = `connection-dot ${status}`;
  elements.connectionLabel.textContent = message;
}

function updateRunOptions(runTags, selected) {
  const currentOptions = [...elements.runSelect.options].map((option) => option.value);
  if (
    currentOptions.length === runTags.length &&
    currentOptions.every((value, index) => value === runTags[index])
  ) {
    elements.runSelect.value = selected || "";
    return;
  }
  elements.runSelect.replaceChildren();
  if (!runTags.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No campaign";
    elements.runSelect.append(option);
  } else {
    runTags.forEach((runTag) => {
      const option = document.createElement("option");
      option.value = runTag;
      option.textContent = runTag;
      elements.runSelect.append(option);
    });
  }
  elements.runSelect.value = selected || "";
}

async function fetchSnapshot({ preserveSelection = true } = {}) {
  if (state.requestInFlight) return;
  state.requestInFlight = true;
  setConnection("", "Syncing");
  const selectedRun = elements.runSelect.value;
  const query = selectedRun ? `?run_tag=${encodeURIComponent(selectedRun)}` : "";
  try {
    const response = await fetch(`/api/state${query}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const snapshot = await response.json();
    state.snapshot = snapshot;
    updateRunOptions(snapshot.run_tags || [], snapshot.run_tag);
    if (
      !preserveSelection ||
      !snapshot.nodes.some((node) => node.id === state.selectedNodeId)
    ) {
      state.selectedNodeId =
        snapshot.best_node_id ||
        snapshot.nodes.find((node) => node.status === "running")?.id ||
        snapshot.nodes[0]?.id ||
        null;
    }
    renderAll();
    setConnection("connected", snapshot.run_tag ? "Live snapshot" : "Waiting");
    elements.updatedAt.textContent = `Updated ${new Date(
      snapshot.generated_at,
    ).toLocaleTimeString()}`;
  } catch (error) {
    setConnection("failed", `Disconnected: ${error.message}`);
  } finally {
    state.requestInFlight = false;
  }
}

function scheduleRefresh() {
  clearInterval(state.refreshTimer);
  state.refreshTimer = null;
  if (elements.liveToggle.checked) {
    state.refreshTimer = window.setInterval(() => fetchSnapshot(), REFRESH_INTERVAL_MS);
  }
}

function renderAll() {
  const snapshot = state.snapshot;
  if (!snapshot) return;
  renderMetrics(snapshot);
  renderTree(snapshot.nodes || []);
  renderSlots(snapshot);
  renderFindings(snapshot.issues || []);
  renderEvents(snapshot.events || []);
  renderInspector();
  renderNodeSearch();
  elements.repoPath.textContent = snapshot.repo || "Repository unavailable";
}

function closeNodeSearch() {
  state.searchOpen = false;
  elements.nodeSearchResults.hidden = true;
  elements.nodeSearchInput.setAttribute("aria-expanded", "false");
}

function renderNodeSearch() {
  const query = elements.nodeSearchInput.value.trim();
  elements.nodeSearch.classList.toggle("has-query", Boolean(query));
  elements.nodeSearchClear.hidden = !query;
  state.searchResults = rankNodes(state.snapshot?.nodes || [], query, 8);
  state.activeSearchIndex = Math.min(
    state.activeSearchIndex,
    Math.max(0, state.searchResults.length - 1),
  );
  elements.nodeSearchResults.replaceChildren();

  if (!query) {
    elements.nodeSearchStatus.textContent = "";
    closeNodeSearch();
    return;
  }

  if (!state.searchResults.length) {
    const empty = document.createElement("div");
    empty.className = "node-search-empty";
    empty.textContent = `No node matches “${query}”.`;
    elements.nodeSearchResults.append(empty);
    elements.nodeSearchStatus.textContent = "No matching research node.";
  } else {
    state.searchResults.forEach((result, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `node-search-result ${
        index === state.activeSearchIndex ? "active" : ""
      }`;
      button.setAttribute("role", "option");
      button.setAttribute("aria-selected", String(index === state.activeSearchIndex));
      const label = document.createElement("span");
      label.className = "node-search-result-id";
      label.textContent = `${result.node.short_id || compactId(result.node.id)} · ${
        result.node.operator || "unknown"
      }`;
      const score = document.createElement("span");
      score.className = "node-search-result-score";
      score.textContent = formatScore(result.node.score);
      const match = document.createElement("span");
      match.className = "node-search-result-match";
      match.textContent = `${result.matchedField} / ${result.matchedValue}`;
      button.append(label, score, match);
      button.addEventListener("pointerenter", () => {
        if (state.activeSearchIndex !== index) {
          state.activeSearchIndex = index;
          renderNodeSearch();
        }
      });
      button.addEventListener("click", () => locateNode(result.node.id));
      elements.nodeSearchResults.append(button);
    });
    elements.nodeSearchStatus.textContent = `${state.searchResults.length} matching research nodes.`;
  }
  elements.nodeSearchResults.hidden = !state.searchOpen;
  elements.nodeSearchInput.setAttribute("aria-expanded", String(state.searchOpen));
}

function centerNodeInTree(nodeId) {
  const group = [...elements.nodes.querySelectorAll(".tree-node")].find(
    (candidate) => candidate.dataset.nodeId === nodeId,
  );
  const transform = group?.getAttribute("transform") || "";
  const match = /translate\(([-\d.]+),([-\d.]+)\)/.exec(transform);
  if (!group || !match) return;
  const stageBounds = elements.treeStage.getBoundingClientRect();
  const scale = Math.max(0.72, state.transform.scale);
  state.transform = {
    x: stageBounds.width / 2 - Number(match[1]) * scale,
    y: stageBounds.height / 2 - Number(match[2]) * scale,
    scale,
  };
  applyTransform();
  group.classList.add("located");
  window.setTimeout(() => group.classList.remove("located"), 1500);
}

function locateNode(nodeId) {
  const nodes = state.snapshot?.nodes || [];
  const byId = new Map(nodes.map((node) => [node.id, node]));
  let current = byId.get(nodeId);
  while (current?.parent && current.parent !== "root") {
    state.collapsed.delete(current.parent);
    current = byId.get(current.parent);
  }
  selectNode(nodeId);
  closeNodeSearch();
  window.requestAnimationFrame(() => centerNodeInTree(nodeId));
}

function renderMetrics(snapshot) {
  const overview = snapshot.overview || {};
  elements.metricBest.textContent = formatScore(overview.best_score);
  const bestNode = snapshot.nodes.find((node) => node.id === snapshot.best_node_id);
  elements.metricBestNode.textContent = bestNode
    ? `${compactId(bestNode.id)} · ${bestNode.operator}`
    : "No scored node";
  elements.metricNodes.textContent = overview.nodes ?? 0;
  elements.metricRunning.textContent = `${overview.running_nodes ?? 0} currently running`;
  elements.metricLeases.textContent = overview.active_leases ?? 0;
  const resources = Object.values(snapshot.resources || {});
  const capacity = resources.reduce(
    (total, resource) => total + Number(resource.capacity || 0),
    0,
  );
  elements.metricCapacity.textContent = `${capacity} total capacity`;
  elements.metricIssues.textContent = overview.issues ?? 0;
  const errors = (snapshot.issues || []).filter(
    (issue) => issue.severity === "error",
  ).length;
  elements.metricIssueLevel.textContent = errors
    ? `${errors} require attention`
    : overview.issues
      ? "Warnings or information"
      : "No inconsistencies";
  elements.metricAlert.classList.toggle("has-issues", Boolean(overview.issues));
}

function buildVisibleTree(nodes) {
  const root = {
    id: "root",
    short_id: "root",
    parent: null,
    operator: "campaign",
    status: "root",
    score: null,
    children: [],
  };
  const byId = new Map([["root", root]]);
  nodes.forEach((node) => byId.set(node.id, { ...node, children: [] }));
  nodes.forEach((node) => {
    const copy = byId.get(node.id);
    const parent = byId.get(node.parent) || root;
    if (copy !== parent) parent.children.push(copy);
  });

  function sortChildren(node) {
    node.children.sort((left, right) => {
      const scoreDelta = (finiteNumber(right.score) ?? -1) - (finiteNumber(left.score) ?? -1);
      return scoreDelta || left.short_id.localeCompare(right.short_id);
    });
    node.children.forEach(sortChildren);
  }
  sortChildren(root);

  const visible = [];
  let row = 0;
  function visit(node, depth) {
    const isCollapsed = state.collapsed.has(node.id);
    const children = isCollapsed ? [] : node.children;
    const startRow = row;
    children.forEach((child) => visit(child, depth + 1));
    if (!children.length) row += 1;
    const endRow = row;
    node.depth = depth;
    node.x = depth * 215;
    node.y = ((startRow + endRow - 1) / 2) * 62;
    node.hiddenChildren = isCollapsed ? node.children.length : 0;
    visible.push(node);
  }
  visit(root, 0);
  return visible;
}

function renderTree(nodes) {
  elements.links.replaceChildren();
  elements.nodes.replaceChildren();
  elements.treeEmpty.hidden = nodes.length > 0;
  if (!nodes.length) {
    state.layoutBounds = null;
    return;
  }

  const visible = buildVisibleTree(nodes);
  const visibleById = new Map(visible.map((node) => [node.id, node]));
  visible
    .filter((node) => node.parent && visibleById.has(node.parent))
    .forEach((node) => {
      const parent = visibleById.get(node.parent);
      const path = createSvg("path", {
        class: `tree-link ${node.on_best_path && parent.on_best_path ? "best" : ""}`,
        d: horizontalCurve(parent.x, parent.y, node.x, node.y),
      });
      elements.links.append(path);
    });

  visible.forEach((node) => {
    const score = finiteNumber(node.score);
    const radius = node.id === "root" ? 11 : 7 + (score ?? 0.15) * 9;
    const group = createSvg("g", {
      class: `tree-node ${node.id === state.selectedNodeId ? "selected" : ""}`,
      transform: `translate(${node.x},${node.y})`,
      "data-node-id": node.id,
      role: "button",
      tabindex: "0",
      "aria-label":
        node.id === "root"
          ? `Campaign root with ${nodes.length} candidates`
          : `${node.operator} candidate ${compactId(node.id)}, status ${node.status}, score ${formatScore(node.score)}`,
    });
    const selectRing = createSvg("circle", {
      class: "node-select-ring",
      r: radius + 7,
    });
    const circle = createSvg("circle", {
      class: "node-core",
      r: radius,
      fill: STATUS_COLORS[node.status] || STATUS_COLORS.unknown,
      stroke: DEVICE_COLORS[node.device] || "var(--rule-bright)",
    });
    group.append(selectRing, circle);

    const label = createSvg("text", {
      class: "node-label",
      x: radius + 9,
      y: -2,
    });
    label.textContent =
      node.id === "root" ? "campaign root" : `${node.operator} · ${compactId(node.id)}`;
    const scoreLabel = createSvg("text", {
      class: "node-score",
      x: radius + 9,
      y: 11,
    });
    scoreLabel.textContent =
      node.id === "root"
        ? `${nodes.length} candidates`
        : `${node.status} / ${formatScore(node.score)}`;
    group.append(label, scoreLabel);

    if (node.children.length) {
      const marker = createSvg("circle", {
        class: "fold-marker",
        cx: -radius - 7,
        cy: 0,
        r: 7,
      });
      const count = createSvg("text", {
        class: "fold-count",
        x: -radius - 7,
        y: 0,
      });
      count.textContent = node.hiddenChildren ? `+${node.hiddenChildren}` : "−";
      group.append(marker, count);
    }

    group.addEventListener("click", (event) => {
      event.stopPropagation();
      if (node.id !== "root") selectNode(node.id);
    });
    group.addEventListener("dblclick", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (!node.children.length) return;
      if (state.collapsed.has(node.id)) state.collapsed.delete(node.id);
      else state.collapsed.add(node.id);
      renderTree(state.snapshot.nodes || []);
    });
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && node.id !== "root") {
        event.preventDefault();
        selectNode(node.id);
      }
      if (event.key === " " && node.children.length) {
        event.preventDefault();
        if (state.collapsed.has(node.id)) state.collapsed.delete(node.id);
        else state.collapsed.add(node.id);
        renderTree(state.snapshot.nodes || []);
      }
    });
    group.addEventListener("pointerenter", (event) => showTooltip(event, node));
    group.addEventListener("pointermove", (event) => positionTooltip(event));
    group.addEventListener("pointerleave", hideTooltip);
    elements.nodes.append(group);
  });

  const maxX = Math.max(...visible.map((node) => node.x)) + 280;
  const maxY = Math.max(...visible.map((node) => node.y)) + 80;
  state.layoutBounds = { minX: -30, minY: -50, maxX, maxY };
  applyTransform();
}

function horizontalCurve(x1, y1, x2, y2) {
  const middle = (x1 + x2) / 2;
  return `M ${x1} ${y1} C ${middle} ${y1}, ${middle} ${y2}, ${x2} ${y2}`;
}

function showTooltip(event, node) {
  elements.tooltip.innerHTML = `
    <strong>${escapeHtml(node.operator)} / ${escapeHtml(compactId(node.id))}</strong>
    <span>Status: ${escapeHtml(node.status)} · Score: ${escapeHtml(
      formatScore(node.score),
    )}</span>
    <span>${escapeHtml(node.hypothesis || node.pair || "No hypothesis recorded")}</span>
  `;
  elements.tooltip.classList.add("visible");
  positionTooltip(event);
}

function positionTooltip(event) {
  const bounds = elements.treeStage.getBoundingClientRect();
  const tooltipBounds = elements.tooltip.getBoundingClientRect();
  const left = Math.min(
    event.clientX - bounds.left + 14,
    bounds.width - tooltipBounds.width - 10,
  );
  const top = Math.min(
    event.clientY - bounds.top + 14,
    bounds.height - tooltipBounds.height - 10,
  );
  elements.tooltip.style.left = `${Math.max(8, left)}px`;
  elements.tooltip.style.top = `${Math.max(8, top)}px`;
}

function hideTooltip() {
  elements.tooltip.classList.remove("visible");
}

function applyTransform() {
  const { x, y, scale } = state.transform;
  elements.viewport.setAttribute("transform", `translate(${x},${y}) scale(${scale})`);
}

function fitTree() {
  if (!state.layoutBounds) return;
  const stageBounds = elements.treeStage.getBoundingClientRect();
  const width = state.layoutBounds.maxX - state.layoutBounds.minX;
  const height = state.layoutBounds.maxY - state.layoutBounds.minY;
  const scale = Math.max(
    0.16,
    Math.min(1.15, (stageBounds.width - 50) / width, (stageBounds.height - 50) / height),
  );
  state.transform = {
    x: 25 - state.layoutBounds.minX * scale,
    y: (stageBounds.height - height * scale) / 2 - state.layoutBounds.minY * scale,
    scale,
  };
  applyTransform();
}

function selectNode(nodeId) {
  state.selectedNodeId = nodeId;
  renderTree(state.snapshot?.nodes || []);
  renderInspector();
}

async function renderInspector() {
  const node = state.snapshot?.nodes.find(
    (candidate) => candidate.id === state.selectedNodeId,
  );
  if (!node) {
    elements.inspectorEmpty.hidden = false;
    elements.inspectorContent.hidden = true;
    elements.inspectorStatus.textContent = "No selection";
    elements.inspectorStatus.className = "status-chip status-unknown";
    return;
  }

  elements.inspectorEmpty.hidden = true;
  elements.inspectorContent.hidden = false;
  elements.inspectorStatus.textContent = node.status;
  elements.inspectorStatus.className = `status-chip status-${node.status}`;
  elements.candidateOperator.textContent = node.operator || "unknown";
  elements.candidateId.textContent = node.short_id || compactId(node.id);
  elements.candidateScore.textContent = formatScore(node.score);
  elements.candidateDevice.textContent = node.device || "not recorded";
  elements.candidateParent.textContent = compactId(node.parent);
  elements.candidateBranch.textContent = node.branches?.join(", ") || "—";
  elements.candidateArtifact.textContent = node.artifact_dir || "not finalized";
  elements.candidateTrust.textContent = node.research_trust || "not recorded";
  elements.candidatePair.textContent = node.pair || "No method pair recorded.";
  renderMethodReferences(node.method_references);
  elements.candidateHypothesis.textContent =
    node.hypothesis || "No hypothesis recorded.";
  elements.candidateFinding.textContent = node.finding || "No analysis finding yet.";
  renderTaskRows(node.tasks || []);
  renderCandidateChecks(node.checks || []);
  elements.candidateLog.textContent = "Loading bounded log tail…";

  const runTag = state.snapshot?.run_tag;
  if (!runTag) return;
  try {
    const response = await fetch(
      `/api/node?run_tag=${encodeURIComponent(runTag)}&node_id=${encodeURIComponent(
        node.id,
      )}`,
      { cache: "no-store" },
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const detail = await response.json();
    if (state.selectedNodeId !== node.id) return;
    const lines = detail.logs?.run || [];
    elements.candidateLog.textContent = lines.length
      ? lines.join("\n")
      : "No finalized run.log is available.";
  } catch (error) {
    elements.candidateLog.textContent = `Could not load logs: ${error.message}`;
  }
}

function renderTaskRows(tasks) {
  elements.taskTableBody.replaceChildren();
  tasks.forEach((task) => {
    const row = document.createElement("tr");
    const values = [
      task.task,
      task.status,
      formatScore(task.initial_top1, 3),
      formatScore(task.final_top1, 3),
      formatScore(task.auc, 3),
    ];
    values.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 1) cell.className = `task-${task.status}`;
      row.append(cell);
    });
    elements.taskTableBody.append(row);
  });
}

function renderCandidateChecks(checks) {
  elements.candidateChecks.replaceChildren();
  if (!checks.length) {
    const item = document.createElement("div");
    item.className = "check-item check-ok";
    item.textContent = "No consistency violations detected.";
    elements.candidateChecks.append(item);
    return;
  }
  checks.forEach((check) => {
    const item = document.createElement("div");
    item.className = `check-item severity-${check.severity}`;
    item.textContent = check.message;
    elements.candidateChecks.append(item);
  });
}

function renderSlots(snapshot) {
  elements.resourcePools.replaceChildren();
  ["cuda"].forEach((device) => {
    const resource = snapshot.resources?.[device] || {
      capacity: 0,
      used: 0,
      available: 0,
    };
    const utilization =
      resource.capacity > 0 ? Math.min(100, (resource.used / resource.capacity) * 100) : 0;
    const pool = document.createElement("div");
    pool.className = `pool pool-${device}`;
    pool.innerHTML = `
      <div class="pool-head">
        <span>${escapeHtml(device)} pool</span>
        <strong>${resource.used}/${resource.capacity}</strong>
      </div>
      <div class="pool-bar"><span style="width:${utilization}%"></span></div>
      <div class="pool-usage">
        <span>${resource.available} available</span>
        <span>${escapeHtml(resource.profile?.cpu_cores ?? "—")} CPU cores / lease</span>
      </div>
    `;
    elements.resourcePools.append(pool);
  });

  elements.slotGrid.replaceChildren();
  const slots = snapshot.slots || [];
  if (!slots.length) {
    const empty = document.createElement("div");
    empty.className = "empty-list";
    empty.textContent = "No build slots are configured yet.";
    elements.slotGrid.append(empty);
    return;
  }
  slots.forEach((slot) => {
    const card = document.createElement("article");
    card.className = "slot-card";
    const lease = slot.lease || {};
    const detail =
      slot.hypothesis ||
      slot.pair ||
      (slot.state === "idle" ? "Available for the next candidate." : "No metadata recorded.");
    card.innerHTML = `
      <div class="slot-card-head">
        <span class="slot-name">slot-${slot.slot}</span>
        <span class="slot-state ${escapeHtml(slot.state)}">${escapeHtml(slot.state)}</span>
      </div>
      <span class="slot-device ${escapeHtml(slot.device || "")}">${escapeHtml(
        slot.device || "unassigned",
      )}</span>
      <p class="slot-detail">${escapeHtml(detail)}</p>
      <span class="slot-resource">${escapeHtml(
        lease.resource_id || "no execution lease",
      )}${lease.gpu_id ? ` / gpu ${escapeHtml(lease.gpu_id)}` : ""}</span>
    `;
    if (slot.node_id) {
      card.addEventListener("click", () => {
        const candidate = snapshot.nodes.find(
          (node) =>
            node.id === slot.node_id ||
            node.id.startsWith(slot.node_id) ||
            slot.node_id.startsWith(node.short_id),
        );
        if (candidate) selectNode(candidate.id);
      });
    }
    elements.slotGrid.append(card);
  });
}

function renderFindings(findings) {
  elements.findingCount.textContent = findings.length;
  elements.findingsList.replaceChildren();
  if (!findings.length) {
    const empty = document.createElement("div");
    empty.className = "empty-list";
    empty.textContent = "All currently observable invariants are consistent.";
    elements.findingsList.append(empty);
    return;
  }
  findings.forEach((finding) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = `finding-item severity-${finding.severity}`;
    item.innerHTML = `
      <strong>${escapeHtml(finding.label || finding.scope || "campaign")}</strong>
      ${escapeHtml(finding.message)}
    `;
    if (finding.node_id) {
      item.addEventListener("click", () => selectNode(finding.node_id));
    } else {
      item.disabled = true;
    }
    elements.findingsList.append(item);
  });
}

function renderEvents(events) {
  elements.eventsList.replaceChildren();
  if (!events.length) {
    const empty = document.createElement("li");
    empty.className = "empty-list";
    empty.textContent = "No campaign events recorded.";
    elements.eventsList.append(empty);
    return;
  }
  events.forEach((event) => {
    const item = document.createElement("li");
    item.className = "event-item";
    if (event.type === "worker_complete") {
      item.innerHTML = `
        Worker completed<br />
        <code>slot-${escapeHtml(event.slot)} / ${escapeHtml(event.node)} / exit ${escapeHtml(
          event.exit,
        )}</code>
      `;
    } else {
      const date = event.epoch
        ? new Date(Number(event.epoch) * 1000).toLocaleTimeString()
        : "unknown time";
      item.innerHTML = `Subagent stopped<br /><code>${escapeHtml(date)}</code>`;
    }
    elements.eventsList.append(item);
  });
}

elements.refreshButton.addEventListener("click", () => fetchSnapshot());
elements.liveToggle.addEventListener("change", scheduleRefresh);
elements.runSelect.addEventListener("change", () => {
  state.selectedNodeId = null;
  state.collapsed.clear();
  elements.nodeSearchInput.value = "";
  closeNodeSearch();
  fetchSnapshot({ preserveSelection: false });
});
elements.nodeSearchInput.addEventListener("input", () => {
  state.activeSearchIndex = 0;
  state.searchOpen = true;
  renderNodeSearch();
});
elements.nodeSearchInput.addEventListener("focus", () => {
  if (elements.nodeSearchInput.value.trim()) {
    state.searchOpen = true;
    renderNodeSearch();
  }
});
elements.nodeSearchInput.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeNodeSearch();
    elements.nodeSearchInput.blur();
    return;
  }
  if (!state.searchResults.length) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const direction = event.key === "ArrowDown" ? 1 : -1;
    state.activeSearchIndex =
      (state.activeSearchIndex + direction + state.searchResults.length) %
      state.searchResults.length;
    state.searchOpen = true;
    renderNodeSearch();
  } else if (event.key === "Enter") {
    event.preventDefault();
    locateNode(state.searchResults[state.activeSearchIndex].node.id);
  }
});
elements.nodeSearchClear.addEventListener("click", () => {
  elements.nodeSearchInput.value = "";
  state.activeSearchIndex = 0;
  renderNodeSearch();
  elements.nodeSearchInput.focus();
});
document.addEventListener("pointerdown", (event) => {
  if (!elements.nodeSearch.contains(event.target)) closeNodeSearch();
});
document.addEventListener("keydown", (event) => {
  const target = event.target;
  const isTyping =
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target?.isContentEditable;
  if (event.key === "/" && !isTyping && !event.metaKey && !event.ctrlKey && !event.altKey) {
    event.preventDefault();
    elements.nodeSearchInput.focus();
    elements.nodeSearchInput.select();
  }
});
elements.fitButton.addEventListener("click", fitTree);
elements.expandButton.addEventListener("click", () => {
  state.collapsed.clear();
  renderTree(state.snapshot?.nodes || []);
  window.setTimeout(fitTree, 20);
});
elements.tree.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  if (event.target.closest(".tree-node")) return;
  state.drag = {
    pointerId: event.pointerId,
    startX: event.clientX,
    startY: event.clientY,
    originX: state.transform.x,
    originY: state.transform.y,
  };
  elements.tree.setPointerCapture(event.pointerId);
  elements.tree.classList.add("dragging");
});
elements.tree.addEventListener("pointermove", (event) => {
  if (!state.drag || event.pointerId !== state.drag.pointerId) return;
  state.transform.x = state.drag.originX + event.clientX - state.drag.startX;
  state.transform.y = state.drag.originY + event.clientY - state.drag.startY;
  applyTransform();
});
function endDrag(event) {
  if (!state.drag || event.pointerId !== state.drag.pointerId) return;
  state.drag = null;
  elements.tree.classList.remove("dragging");
}
elements.tree.addEventListener("pointerup", endDrag);
elements.tree.addEventListener("pointercancel", endDrag);
elements.tree.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    const bounds = elements.tree.getBoundingClientRect();
    const pointerX = event.clientX - bounds.left;
    const pointerY = event.clientY - bounds.top;
    const previousScale = state.transform.scale;
    const nextScale = Math.max(
      0.12,
      Math.min(2.8, previousScale * Math.exp(-event.deltaY * 0.0012)),
    );
    const worldX = (pointerX - state.transform.x) / previousScale;
    const worldY = (pointerY - state.transform.y) / previousScale;
    state.transform.x = pointerX - worldX * nextScale;
    state.transform.y = pointerY - worldY * nextScale;
    state.transform.scale = nextScale;
    applyTransform();
  },
  { passive: false },
);
elements.tree.addEventListener("click", hideTooltip);
window.addEventListener("resize", () => {
  if (state.layoutBounds) fitTree();
});

fetchSnapshot({ preserveSelection: false }).then(() => {
  window.setTimeout(fitTree, 30);
});
scheduleRefresh();
