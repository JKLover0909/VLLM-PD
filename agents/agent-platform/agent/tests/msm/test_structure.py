def test_modules_split():
    from domain.msm.llm import LLM
    from domain.msm.prompts import SYSTEM
    from domain.msm.insight import digest
    from domain.msm import agent
    assert agent.LLM is LLM and agent.SYSTEM is SYSTEM
    assert callable(digest.build_digest) and digest.GROUPS == ("overdue", "expiringSoon", "inProgress", "msa")
