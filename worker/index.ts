import { Container } from "@cloudflare/containers";
import { renderMaintenanceHtml } from "./maintenance";

export interface Env {
  MEIIIE_CONTAINER: DurableObjectNamespace<MeiiieContainer>;
  ASSETS: Fetcher;
  COLAB_GPU_URL?: string;
  MAINTENANCE_MODE?: string;
}

export class MeiiieContainer extends Container {
  defaultPort = 8080;
  sleepAfter = "3m";
  enableInternet = false;
}

// Edge-cached model catalog so visitors loading the Neko Aurora UI do NOT wake the Container ($0)
function buildPublicModels(gpuActive: boolean) {
  const models: Array<Record<string, unknown>> = [];
  if (gpuActive) {
    models.push({
      id: "meiiie-1b-v4",
      name: "Meiiie Ngo 1.2 · Neko Core",
      short_name: "Meiiie Ngo 1.2",
      tier: "free",
      tier_label: "Mới nhất · 25B tok",
      tagline:
        "Mô hình thuần Việt 991M tham số huấn luyện từ đầu trên 25 tỷ token (CISPO v2b), chạy trực tiếp trên A100 80 GB CUDA Graphs, trả lời sâu rộng không giới hạn độ dài.",
      params_label: "991M · BF16",
      speed_label: "A100 GPU Batched",
      available: true,
      is_default: true,
      status_label: "Sẵn sàng · A100 GPU",
      size_mb: 2018.4,
      has_fact_bank: false,
      loaded: true,
    });
  }
  models.push({
    id: "meiiie-350m-v3",
    name: "Meiiie 350M v3 · Chặng 6B (SFT v10)",
    short_name: "350M v3 · 6B",
    tier: "free",
    tier_label: "5,46B tok",
    tagline:
      "Thế hệ 350M v3 (5,46B token sạch + SFT v10 Lõi Khôn & Duyên Ngầm, 86,7% đa lượt đáp ngắn), dự phòng 24/7 trên Cloudflare Containers.",
    params_label: "351M · FP16",
    speed_label: "Cloudflare Edge",
    available: true,
    is_default: !gpuActive,
    status_label: "Sẵn sàng",
    size_mb: 702.3,
    has_fact_bank: false,
    loaded: true,
  });
  return {
    default_model_id: gpuActive ? "meiiie-1b-v4" : "meiiie-350m-v3",
    gpu_accelerated: gpuActive,
    backend_mode: gpuActive ? "a100_gpu" : "cloudflare_edge",
    consent_required: true,
    models,
    modes: [
      { id: "chat", label: "Trò chuyện", short_label: "Trò chuyện", description: "Hỏi đáp tiếng Việt tự nhiên." },
      { id: "poem", label: "Làm thơ lục bát", short_label: "Thơ lục bát", description: "Sáng tác thơ lục bát kèm chấm niêm luật." },
      { id: "essay", label: "Viết tản văn", short_label: "Tản văn", description: "Viết tản văn và lời chúc giàu hình ảnh Việt." },
      { id: "continue", label: "Viết tiếp đoạn văn", short_label: "Viết tiếp", description: "Viết nối tiếp từ câu mở đầu của bạn." },
    ],
    queue: { active: 0, waiting: 0, max_queue: 64, mode: gpuActive ? "batched_gpu" : "concurrent" },
  };
}

async function proxyToColabGpu(request: Request, url: URL, gpuBaseUrl: string, bodyBuf?: ArrayBuffer): Promise<Response | null> {
  const target = new URL(url.pathname + url.search, gpuBaseUrl.replace(/\/+$/, ""));
  const headers = new Headers(request.headers);
  headers.delete("host");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  try {
    const resp = await fetch(target.toString(), {
      method: request.method,
      headers,
      body: bodyBuf !== undefined ? bodyBuf : undefined,
      redirect: "manual",
      signal: ctrl.signal,
    });
    clearTimeout(timer);
    if (resp.status >= 500) {
      return null;
    }
    const outHeaders = new Headers(resp.headers);
    outHeaders.set("X-Meiiie-Backend", "colab-a100-gpu");
    return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers: outHeaders });
  } catch {
    clearTimeout(timer);
    return null;
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const isMaintenance = (env.MAINTENANCE_MODE || "").trim().toLowerCase() === "true";

    // 0. Full-site Maintenance Mode (zero container wake, instant editorial page)
    if (isMaintenance) {
      if (url.pathname.startsWith("/api/")) {
        return new Response(
          JSON.stringify({
            status: "maintenance",
            message: "Meiiie đang tạm bảo trì để nâng cấp thế hệ Meiiie Ngo 1.2.",
          }),
          {
            status: 503,
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "Cache-Control": "no-store",
              "Retry-After": "3600",
              "X-Meiiie-Mode": "maintenance",
            },
          },
        );
      }
      return new Response(renderMaintenanceHtml(), {
        status: 503,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
          "Retry-After": "3600",
          "X-Meiiie-Mode": "maintenance",
        },
      });
    }

    const gpuUrl = (env.COLAB_GPU_URL || "").trim();

    // 1. Serve /api/public/models at the Edge without waking the container
    if (url.pathname === "/api/public/models" && request.method === "GET") {
      return new Response(JSON.stringify(buildPublicModels(Boolean(gpuUrl))), {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "public, max-age=30",
        },
      });
    }

    // 2. Route live inference & health checks: try Colab Blackwell GPU first, seamlessly fall back to Cloudflare Container
    if (url.pathname.startsWith("/api/")) {
      const hasBody = request.method !== "GET" && request.method !== "HEAD";
      const bodyBuf = hasBody ? await request.arrayBuffer() : undefined;

      if (gpuUrl) {
        const gpuResp = await proxyToColabGpu(request, url, gpuUrl, bodyBuf);
        if (gpuResp) {
          return gpuResp;
        }
      }

      const id = env.MEIIIE_CONTAINER.idFromName("meiiie-primary");
      const stub = env.MEIIIE_CONTAINER.get(id);
      const fallbackReq = hasBody
        ? new Request(request.url, { method: request.method, headers: request.headers, body: bodyBuf })
        : request;
      const cfResp = await stub.fetch(fallbackReq);
      const outHeaders = new Headers(cfResp.headers);
      outHeaders.set("X-Meiiie-Backend", "cloudflare-container");
      return new Response(cfResp.body, { status: cfResp.status, statusText: cfResp.statusText, headers: outHeaders });
    }

    // 3. Serve Neko Aurora UI straight from Cloudflare Workers Static Assets ($0)
    if (url.pathname === "/app" || url.pathname === "/app/") {
      const idxUrl = new URL("/app/index.html", url.origin);
      return env.ASSETS.fetch(new Request(idxUrl.toString(), request));
    }
    return env.ASSETS.fetch(request);
  },
};
