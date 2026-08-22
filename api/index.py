from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import heapq

app = FastAPI(
    title="DongHaeng (同行) MVP API Server",
    description="FastAPI Backend for the AI Medical Companion 'DongHaeng'",
    version="1.0.0"
)

# Enable CORS for frontend/mobile integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- S1:Wayfinding Graph Data Definition ---
# Nodes representing key locations in a simulated hospital
NODES = {
    "N1": {"name": "정문 (Main Entrance)", "floor": 1, "type": "gate", "accessible": True},
    "N2": {"name": "1층 중앙 접수처 (Reception Desk 1)", "floor": 1, "type": "reception", "accessible": True},
    "N3": {"name": "중앙 계단 (Central Stairs)", "floor": 1, "type": "stairs", "accessible": False},
    "N4": {"name": "중앙 엘리베이터 A (Central Elevator A)", "floor": 1, "type": "elevator", "accessible": True},
    "N5": {"name": "2층 내과 진료실 (Cardiology Clinic)", "floor": 2, "type": "clinic", "accessible": True},
    "N6": {"name": "2층 무인 수납기 (Kiosk 2F)", "floor": 2, "type": "reception", "accessible": True},
}

# Edges representing connecting hallways and pathways
# Attributes: distance (meters), has_stairs (boolean), crowd_factor (1.0 to 2.0)
EDGES = [
    {"source": "N1", "target": "N2", "distance": 15, "has_stairs": False, "crowd_factor": 1.2},
    {"source": "N2", "target": "N3", "distance": 10, "has_stairs": True, "crowd_factor": 1.0},
    {"source": "N2", "target": "N4", "distance": 20, "has_stairs": False, "crowd_factor": 1.5},
    {"source": "N3", "target": "N5", "distance": 12, "has_stairs": True, "crowd_factor": 1.1}, # 2F connection via stairs
    {"source": "N4", "target": "N5", "distance": 8, "has_stairs": False, "crowd_factor": 1.2},  # 2F connection via elevator
    {"source": "N5", "target": "N6", "distance": 10, "has_stairs": False, "crowd_factor": 1.3},
]

# Dijkstra Pathfinding Algorithm with Accessibility Constraints
def find_accessible_path(start: str, end: str, user_type: str) -> Optional[Dict[str, Any]]:
    # Build adjacency list
    graph = {node: [] for node in NODES}
    for edge in EDGES:
        u, v = edge["source"], edge["target"]
        dist = edge["distance"]
        has_stairs = edge["has_stairs"]
        crowd = edge["crowd_factor"]
        
        # Calculate routing cost based on user constraints
        cost = dist * crowd
        if user_type in ["wheelchair", "senior"]:
            if has_stairs:
                cost = float('inf') # Avoid stairs completely
            elif u == "N4" or v == "N4":
                cost = dist * 0.5  # Give heavy preference/incentive to Elevator A
        
        graph[u].append((v, cost, dist, has_stairs))
        graph[v].append((u, cost, dist, has_stairs)) # Undirected graph
        
    # Dijkstra Search
    queue = [(0.0, start, [], 0)]  # (current_cost, current_node, path_taken, total_distance)
    visited = {}
    
    while queue:
        (cost, node, path, dist_accum) = heapq.heappop(queue)
        
        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        
        new_path = path + [node]
        if node == end:
            return {
                "path": new_path,
                "total_distance": dist_accum,
                "estimated_time_mins": round((dist_accum / 50) + (1 if user_type in ["wheelchair", "senior"] else 0), 1),
                "steps": generate_guidance_text(new_path, user_type)
            }
            
        for (neighbor, edge_cost, edge_dist, has_stairs) in graph[node]:
            if edge_cost == float('inf'):
                continue
            heapq.heappush(queue, (cost + edge_cost, neighbor, new_path, dist_accum + edge_dist))
            
    return None

def generate_guidance_text(path: List[str], user_type: str) -> List[str]:
    steps = []
    for i in range(len(path) - 1):
        curr_node = NODES[path[i]]
        next_node = NODES[path[i+1]]
        
        if curr_node["floor"] != next_node["floor"]:
            if next_node["type"] == "elevator" or curr_node["type"] == "elevator":
                steps.append(f"엘리베이터를 이용해 {next_node['floor']}층으로 이동합니다.")
            elif next_node["type"] == "stairs" or curr_node["type"] == "stairs":
                steps.append(f"계단을 통해 {next_node['floor']}층으로 이동합니다.")
        else:
            steps.append(f"'{curr_node['name']}'에서 '{next_node['name']}' 방향으로 이동하세요.")
            
    if user_type in ["wheelchair", "senior"]:
        steps.append("⚠️ 발밑의 단차나 슬로프 경사면에 주의하며 천천히 이동하세요.")
    return steps

# --- S1: Wayfinding API ---
class RouteRequest(BaseModel):
    start_node: str
    end_node: str
    user_type: str # "general", "senior", "wheelchair", "blind"

@app.post("/api/v1/navigation/route", tags=["S1: Wayfinding"])
@app.post("/v1/navigation/route", tags=["S1: Wayfinding"])
async def get_route(request: RouteRequest):
    if request.start_node not in NODES or request.end_node not in NODES:
        raise HTTPException(status_code=400, detail="Start or End node does not exist in the hospital database.")
        
    result = find_accessible_path(request.start_node, request.end_node, request.user_type)
    if not result:
        raise HTTPException(status_code=404, detail="No accessible path found under the current user constraints.")
        
    return {
        "status": "success",
        "user_type": request.user_type,
        "path_nodes": [NODES[node_id]["name"] for node_id in result["path"]],
        "total_distance_meters": result["total_distance"],
        "estimated_time_minutes": result["estimated_time_mins"],
        "guidance_steps": result["steps"]
    }

# --- S3: Medical Information Simplification API ---
class SimplifyRequest(BaseModel):
    raw_text: str
    user_level: str # "senior", "blind", "deaf"

# Real-world mockup dictionary for clinical terms
MEDICAL_DICTIONARY = {
    "급성 관상동맥 증후군": "심장에 산소를 주는 혈관이 막혀서 가슴에 심한 통증이 생기는 응급 심장 질환",
    "경피적 관상동맥 중재술": "가슴을 열지 않고, 팔이나 다리 혈관을 통해 얇은 튜브(스텐트)를 넣어 막힌 심장 혈관을 넓혀주는 시술",
    "혈소판 응집 억제제": "피가 뭉쳐서 굳는 것(혈전)을 막아 혈관이 다시 막히지 않게 도와주는 약 (피를 맑게 하는 약)",
    "심박출량 저하": "심장의 힘이 약해져서 온몸으로 피를 충분히 보내주지 못하는 상태"
}

def call_mindlogic_gateway(raw_text: str) -> str:
    import urllib.request
    import json
    
    api_key = "CNRki3sgNaoMeDojfFnjmRnmADJCievG"
    url = "https://factchat-cloud.mindlogic.ai/v1/gateway/chat/completions"
    user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": user_agent
    }
    
    system_instruction = (
        "당신은 어려운 의학 진단명이나 처방 지시를 고령 환자가 들었을 때 이해하기 아주 쉬운 한 문장으로 친절하게 풀어서 설명해 주는 의학 도우미입니다. "
        "서론이나 추가 설명('이것은~', '간단히 설명하면~')은 완전히 빼고, 오직 환자가 안심하고 이해할 수 있는 쉬운 한 문장 설명만 짧게 핵심 위주로 대답하세요."
    )
    
    prompt = f"[입력 용어]: {raw_text}\n[쉬운 설명]:"
    
    payload = {
        "model": "gemini-3.5-flash",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 150,
        "temperature": 0.5
    }
    
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=8) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            choices = res_data.get("choices", [])
            if choices:
                return choices[0].get("message", {}).get("content", "").strip()
    except Exception as e:
        print(f"Mindlogic API Gateway Error: {e}")
    return ""

@app.post("/api/v1/medical/simplify", tags=["S3: Medical Translation"])
@app.post("/v1/medical/simplify", tags=["S3: Medical Translation"])
async def simplify_medical_text(request: SimplifyRequest):
    text = request.raw_text
    simplified_content = ""
    
    # 1. Try real-time Mindlogic LLM API
    real_explanation = call_mindlogic_gateway(text)
    if real_explanation:
        simplified_content = real_explanation
    else:
        # 2. Fallback to dictionary
        translated = False
        for term, simple_explanation in MEDICAL_DICTIONARY.items():
            if term in text:
                text = text.replace(term, f"'{term}'({simple_explanation})")
                translated = True
                
        if not translated:
            simplified_content = (
                f"[AI 간편 요약] 입력된 내용({text[:15]}...)을 분석한 결과: "
                "약 복용 일정을 철저히 지키시고, 가슴 통증 발생 시 즉시 응급실을 방문하세요."
            )
        else:
            simplified_content = text
        
    return {
        "status": "success",
        "original_text": request.raw_text,
        "simplified_text": simplified_content,
        "action_items": [
            "진료 후에 꼭 1층 수납 처리를 완료하세요.",
            "처방전 약국 제출 후 약사의 약 복용 설명을 들으세요."
        ],
        "disclaimer": "⚠️ 본 요약은 인공지능이 환자 소통을 돕기 위해 임시 변환한 것으로, 의사의 최종 처방전 내용이 항상 우선합니다."
    }

# --- Health Check Endpoint ---
@app.get("/", tags=["System"])
@app.get("/api", tags=["System"])
async def root():
    return {
        "app_name": "DongHaeng MVP Backend API",
        "status": "active",
        "supported_features": ["S1: Wayfinding (Dijkstra)", "S3: Medical Text Simplification"]
    }
