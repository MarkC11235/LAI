import type { JarvisSettings, PeerTelemetry, RegistryModel } from "../types";

export interface ComputeTargetGroup {
  id: string;
  label: string;
  subtitle: string;
  isPeer: boolean;
  peerKey?: string;
  peerUp?: boolean;
  tone: "cyan" | "amber" | "emerald" | "crimson";
  models: RegistryModel[];
}

export function isTextModel(m: RegistryModel): boolean {
  return m.engine !== "sd.cpp" && m.modality !== "image" && m.modality !== "video";
}

export function modelTargetId(model: RegistryModel): string {
  return (model.device || "ALL").toUpperCase();
}

export function findModelTarget(modelId: string | null | undefined, models: RegistryModel[]): string | null {
  if (!modelId) return null;
  const hit = models.find((m) => m.id === modelId);
  if (hit) return modelTargetId(hit);
  if (modelId.includes("/")) return modelId.split("/", 1)[0].toUpperCase();
  return null;
}

export function groupModelsByTarget(
  models: RegistryModel[],
  peers: PeerTelemetry[] = [],
): ComputeTargetGroup[] {
  const textModels = models.filter(isTextModel);
  const peerById = new Map(peers.map((p) => [p.id.toUpperCase(), p]));
  const buckets = new Map<string, RegistryModel[]>();

  for (const m of textModels) {
    const key = modelTargetId(m);
    const list = buckets.get(key) ?? [];
    list.push(m);
    buckets.set(key, list);
  }

  const orderedKeys: string[] = [];
  for (const localKey of ["SYCL0", "SYCL1"]) {
    if (buckets.has(localKey)) orderedKeys.push(localKey);
  }
  const peerKeys = Array.from(buckets.keys())
    .filter((k) => k !== "SYCL0" && k !== "SYCL1" && k !== "ALL")
    .sort();
  orderedKeys.push(...peerKeys);
  if (buckets.has("ALL")) orderedKeys.push("ALL");

  return orderedKeys.map((key) => {
    const list = buckets.get(key) ?? [];
    const first = list[0];
    const peerInfo = peerById.get(key);
    const isPeer = Boolean(first?.peer || peerInfo);

    if (key === "SYCL0") {
      return {
        id: "SYCL0",
        label: "SYCL0",
        subtitle: "LOCAL GPU 0 · CLICK FOR J.A.R.V.I.S.",
        isPeer: false,
        tone: "cyan",
        models: list,
      };
    }
    if (key === "SYCL1") {
      return {
        id: "SYCL1",
        label: "SYCL1",
        subtitle: "LOCAL GPU 1 · CLICK FOR SYCL1 AGENT",
        isPeer: false,
        tone: "amber",
        models: list,
      };
    }
    if (key === "ALL") {
      return {
        id: "ALL",
        label: "ALL",
        subtitle: "BOTH LOCAL CARDS (EVICTS SYCL0 + SYCL1)",
        isPeer: false,
        tone: "crimson",
        models: list,
      };
    }
    const peerLabel = peerInfo?.label || first?.peer_label || key;
    return {
      id: key,
      label: peerLabel !== key ? `${key} · ${peerLabel}` : key,
      subtitle: `${peerLabel.toUpperCase()} · REMOTE NODE (CONCURRENT)`,
      isPeer,
      peerKey: peerInfo?.key || first?.peer || key.toLowerCase(),
      peerUp: peerInfo?.up,
      tone: "emerald",
      models: list,
    };
  });
}

export function resolveEffectiveTargetModels(
  settings: JarvisSettings,
  models: RegistryModel[],
): Record<string, string> {
  const groups = groupModelsByTarget(models);
  const raw = settings.agent_models_by_target ?? {};
  const normalized: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (v) normalized[k.toUpperCase()] = v;
  }

  const resolved: Record<string, string> = {};
  for (const group of groups) {
    const ids = new Set(group.models.map((m) => m.id));
    const saved = normalized[group.id];
    if (saved && ids.has(saved)) {
      resolved[group.id] = saved;
    } else if (settings.default_coding_model && ids.has(settings.default_coding_model)) {
      resolved[group.id] = settings.default_coding_model;
    } else if (group.models.length > 0) {
      resolved[group.id] = group.models[0].id;
    }
  }
  return resolved;
}
