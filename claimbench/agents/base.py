from claimbench.env import Episode


class Agent:
    name = "agent"
    model = "-"

    def run(self, ep: Episode) -> None:
        """Drive the episode until it's done (submitted or out of steps)."""
        raise NotImplementedError

    def usage(self) -> dict:
        return {}


class OracleAgent(Agent):
    """Submits the answer key. Used to check that the grader gives a perfect score."""

    name = "oracle"

    def run(self, ep: Episode) -> None:
        a = ep.task.answer()
        ep.step("submit", {"fields": a["fields"], "decision": a["decision"], "reasons": a["reasons"],
                           "citations": a["citations"]})
