import "server-only";

/**
 * The password for the server-side default-user login, or undefined when none
 * is configured. There is deliberately no built-in value: with
 * DEFAULT_USER_PASSWORD unset, no route attempts the login.
 */
export function getDefaultUserPassword(): string | undefined {
  return process.env.DEFAULT_USER_PASSWORD || undefined;
}
