import { defineConfig } from "eslint/config";
import nextConfig from "eslint-config-next";
import tseslint from "typescript-eslint";

export default defineConfig([
  ...nextConfig,
  {
    plugins: {
      "@typescript-eslint": tseslint.plugin,
    },
    rules: {
      "@typescript-eslint/no-unused-vars": ["warn", { argsIgnorePattern: "^_" }],
      "react/no-unescaped-entities": "off",
    },
  },
]);