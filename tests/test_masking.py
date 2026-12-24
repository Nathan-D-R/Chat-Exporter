"""Secrets in commands are masked. Every value here is made up, and key-shaped ones are built from parts."""

import unittest

from chat_exporter.actions import request_actions
from chat_exporter.masking import MASK, mask_secrets
from chat_exporter.parser import ChatRequest, ResponsePart, ToolCall

FAKE = "Zx9" * 8


class MaskingTests(unittest.TestCase):
    def test_secrets_are_masked(self):
        for text in (
            f"export DB_PASSWORD={FAKE}", f"API_KEY='{FAKE}' ./run", f"tool --password {FAKE} go",
            f"tool --api-key={FAKE}", f'curl -d \'{{"client_secret": "{FAKE}"}}\' https://example.test',
            f"curl -H 'Authorization: Bearer {FAKE}' https://example.test",
            f'curl -H "Authorization: {FAKE}" https://example.test',
            f"curl -u someone:{FAKE} https://example.test", f"git clone https://me:{FAKE}@example.test/r.git",
            f"sshpass -p {FAKE} ssh host", "echo " + "gh" + "p_" + FAKE, "echo " + "s" + "k-" + FAKE,
            f"docker login -u a -p {FAKE} example.test", f"docker login -u a -p{FAKE} x", f"mysql -uroot -p{FAKE} db", f"curl -sSu admin:{FAKE} x",
            f"DB_PASS={FAKE} ./run", f"MYSQL_PWD={FAKE} mysql", f"redis-cli -h x -a {FAKE} ping",
            f"curl -H 'Cookie: session={FAKE}' x", f"curl -H 'X-Auth-Key: {FAKE}' x", f"tool --pass {FAKE}",
            f"psql postgres://app:p@{FAKE}@db/x", f"cat > c.yml <<E\npassword: {FAKE}\nE",
            f"password: {FAKE} # prod", f"docker exec db mysql -uroot -p{FAKE}", f"/usr/bin/mysqldump -p{FAKE} db",
            "-----BEGIN " + "PRIVATE KEY-----\n" + FAKE,
        ):
            masked = mask_secrets(text)
            self.assertNotIn(FAKE, masked, text)
            self.assertIn(MASK, masked, text)

    def test_ordinary_commands_are_left_alone(self):
        for text in (
            "git push origin main", "export TOKEN=$OTHER", "tool --token-file /run/key", "run max_tokens=5000",
            "grep -rn password src/", "curl http://example.test:8080/a@b", "ssh -p 2222 me@example.test",
            "tool --password-file x --token $T", "scp a user@host:/b", "PASSWORD= ./run",
            "docker login --password-stdin example.test", "pg_dump --no-password salesdb",
            "cargo test secrets::tests::masks_url", "pytest tests/test_auth.py::TestToken::test_refresh",
            'git commit -m "secrets: mask more shapes"', "ansible-playbook --private-key deploy.pem x.yml",
            "find app/login -path '*/api/*'", "find /var/lib/mysql -print", "grep -r mysql src -print0",
            "pytest tests/login -p no:cacheprovider", 'git commit -m "cookie: set SameSite on session"',
            "mysql -u root -p db", "echo $PWD && OLDPWD=/x make bypass=1 compass=2", "mkdir -p login && mkdir -p x",
        ):
            self.assertEqual(mask_secrets(text), text)

    def test_long_input_stays_fast_and_actions_are_masked(self):
        mask_secrets("a-b" * 100_000)
        mask_secrets("curl " * 5_000)
        call = ToolCall(name="Bash", command=f"login --password {FAKE}", output=f"bad token={FAKE}", is_error=True)
        action = request_actions(ChatRequest(response_parts=[ResponsePart("tool_call", tool=call)]))[0]
        self.assertNotIn(FAKE, action.text + action.detail)


if __name__ == "__main__":
    unittest.main()
