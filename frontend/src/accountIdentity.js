export function isAdminAccount(user) {
  return user?.is_admin === true || user?.account_type === "admin";
}

export function accountRoleLabel(user) {
  return isAdminAccount(user) ? "Admin" : "User";
}

export function accountSummary(user) {
  return {
    email: typeof user?.email === "string" ? user.email : "",
    role: accountRoleLabel(user),
  };
}
