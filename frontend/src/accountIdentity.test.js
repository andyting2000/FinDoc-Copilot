import assert from "node:assert/strict";
import test from "node:test";

import {
  accountRoleLabel,
  accountSummary,
  isAdminAccount,
} from "./accountIdentity.js";

test("normal authenticated account maps to User", () => {
  const user = {
    user_id: "internal-user-id",
    email: "alice@example.com",
    is_admin: false,
    account_type: "user",
  };

  assert.equal(isAdminAccount(user), false);
  assert.equal(accountRoleLabel(user), "User");
  assert.deepEqual(accountSummary(user), {
    email: "alice@example.com",
    role: "User",
  });
  assert.equal(Object.hasOwn(accountSummary(user), "user_id"), false);
});

test("canonical admin auth data maps to Admin", () => {
  assert.equal(isAdminAccount({ is_admin: true, account_type: "admin" }), true);
  assert.equal(accountRoleLabel({ is_admin: true, account_type: "admin" }), "Admin");
  assert.equal(accountRoleLabel({ is_admin: false, account_type: "admin" }), "Admin");
});
