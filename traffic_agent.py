"""Task-aware traffic recommendations for the C04 SUMO console."""

PHASE_LABELS = ("南北向", "東西向", "行人專用")
GOALS = {
    "balanced": ("人車均衡", 0.9, 0.25),
    "venue": ("優先疏散球場側", 4.0, 0.18),
    "pedestrian": ("優先降低行人等待", 0.2, 1.8),
}
DEFAULT_GOAL = "balanced"

TRADEOFFS = (
    "南北向優先消化崇德路車流，東西向和行人需等待下一次放行。",
    "東西向涵蓋球場側來車，南北向和行人需等待下一次放行。",
    "行人專用時相期間，車輛兩向都需等候。",
)


class TrafficAgent:
    def __init__(self, dqn=None, ppo=None):
        self.models = (("DQN", dqn), ("PPO", ppo))

    @staticmethod
    def observe(env):
        return {"time": env.t, "west_queue": env.queues[3], "pedestrian_wait": max(env.ped_oldest),
                "pedestrians": sum(env.ped_queues), "phase": env.green, "stage": env.stage}

    def plan(self, env, goal, camera=None):
        label, west_weight, walker_weight = GOALS[goal]
        imported = getattr(env, "profile", None) == "video"
        queue_label = "西側" if imported else "球場側"
        if imported and goal == "venue":
            label = "優先疏散西側"
        obs = self.observe(env)
        allowed = env.allowed()
        votes = {}
        if len(allowed) > 1 and not imported:
            state = env.observation()
            votes = {name: int(model.choose(state, allowed))
                     for name, model in self.models if model is not None}

        pressures = env.pressures()
        inbounds = None
        if imported:
            n, e, s, w = env.approaching
            inbounds = (n + s, e + w, 0)
        bonuses = (0, west_weight * obs["west_queue"],
                   walker_weight * obs["pedestrian_wait"])
        # One observed approach provides supplementary evidence for the east-west phase only.
        camera_weight = {"balanced": 0.9, "venue": 2.0, "pedestrian": 0.2}[goal]
        camera_bonus = min(20, camera_weight * camera["queue"]) if camera else 0
        candidates = []
        for phase in range(3):
            model_votes = [name for name, preferred in votes.items() if preferred == phase]
            base = pressures[phase] + (6 if phase == env.green else 0)
            if inbounds is not None:
                queued = sum(env.queues[phase::2]) if phase < 2 else 0
                # The replay has short approaches. Watch vehicles still moving toward the line.
                base = pressures[phase] + 1.5 * (inbounds[phase] - queued)
                if phase == env.green and inbounds[phase]:
                    base += 4
            task_bonus = bonuses[phase]
            observed_bonus = camera_bonus if phase == 1 else 0
            score = round(float(base + task_bonus + observed_bonus + 2 * len(model_votes)), 2)
            candidates.append({
                "phase": phase, "label": PHASE_LABELS[phase], "allowed": phase in allowed,
                "base": round(float(base), 2), "task_bonus": round(task_bonus, 2),
                "votes": model_votes, "camera_bonus": round(observed_bonus, 2), "score": score if phase in allowed else None,
                "tradeoff": TRADEOFFS[phase],
            })
        ranked = sorted((c for c in candidates if c["allowed"]),
                        key=lambda c: (-c["score"], c["phase"] != env.green, c["phase"]))
        selected = ranked[0]
        if env.stage != "green":
            reason = "正在完成黃燈或全紅清空，等過渡結束後再比較。"
        elif len(allowed) == 1 and env.green != 2 and obs["pedestrian_wait"] >= env.pedestrian_priority_s and allowed == (2,):
            reason = f"行人已等 {obs['pedestrian_wait']} 秒，觸發模擬行人優先門檻。"
        elif len(allowed) == 1 and selected["phase"] != env.green:
            reason = f"目前放行已達最長綠燈，接著切換為{selected['label']}。"
        elif len(allowed) == 1:
            reason = "最短綠燈尚未結束，依時相限制維持放行。"
        else:
            runner_up = ranked[1]
            reason = (f"以「{label}」評分，{selected['label']} {selected['score']:.1f} 分、"
                      f"{runner_up['label']} {runner_up['score']:.1f} 分。")
            if inbounds is not None:
                reason += f"進口道上南北 {inbounds[0]} 輛、東西 {inbounds[1]} 輛，含行駛中及停等車輛。"
            else:
                reason += f"{queue_label}排隊 {obs['west_queue']} 輛，行人最久等 {obs['pedestrian_wait']} 秒。"
        if camera and len(allowed) > 1:
            reason += f"影像觀測區排隊估計 {camera['queue']} 輛，東西向加 {camera_bonus:.1f} 分。"
        tradeoff = selected["tradeoff"].replace("崇德路", "主路").replace("球場側", "西側") if imported else selected["tradeoff"]
        return {"camera": camera, "goal": goal, "goal_label": label, "target": selected["phase"],
                "reason": reason, "evidence": obs, "candidates": candidates,
                "tradeoff": None if env.stage != "green" else tradeoff}
