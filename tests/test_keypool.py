import asyncio

import httpx

from app import keypool


def test_rotates_on_429_and_remembers():
    seen = []

    def handler(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(429 if request.headers["authorization"] == "Bearer t-one" else 200)

    first = keypool.register("Test", "t-one, t-two")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for _ in range(2):
                r = await client.post("https://x.test/", headers={"Authorization": f"Bearer {first}"}, content=b"a")
                assert r.status_code == 200

    asyncio.run(run())
    assert seen == ["Bearer t-one", "Bearer t-two", "Bearer t-two"]
