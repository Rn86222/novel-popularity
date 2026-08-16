from novel_popularity import hello


def test_hello_returns_greeting() -> None:
    assert hello() == "Hello from novel-popularity!"
