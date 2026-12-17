# Git Commit Rules

When generating Git commit messages, pull request titles, or executing
`git commit` commands, strictly follow the Conventional Commits v1.0.0
specification.

## Format

`<type>[optional (<scope>)]: <description>`

## Rules

1. Use only these types in lowercase:
   - `feat`: A new feature for the user
   - `fix`: A bug fix
   - `docs`: Documentation-only changes
   - `style`: Formatting, missing semi-colons, whitespace (no code logic change)
   - `refactor`: Code change that neither fixes a bug nor adds a feature
   - `perf`: Code change that improves performance
   - `test`: Adding or updating tests
   - `build`: Changes affecting the build system or external dependencies
   - `ci`: Changes to CI/CD configuration files and scripts
   - `chore`: Maintenance tasks that don't modify `src` or `test` files
2. The scope is optional and should be a lowercase noun describing the module
   or component affected (for example, `feat(auth):`, `fix(api):`, or
   `chore(deps):`).
3. Use the imperative, present tense (`add`, not `added` or `adds`).
4. Start the description with a lowercase letter and do not end it with a
   period.
5. Keep the entire header line under 72 characters.
6. For breaking changes, append `!` before the colon (for example,
   `feat(api)!: drop support for v1 endpoints`) and explain the change in
   the commit body starting with `BREAKING CHANGE: `.
7. Optionally add a body or footer after one blank line. Explain what and why,
   not how. Reference issues in the footer (for example, `Closes #123`).
8. Keep commits atomic; separate distinct logical changes into separate
   commits.

## Examples

- Good: `feat(rag): add vector cache lookup before embedding`
- Good: `fix(db): handle null connection pool timeout`
- Bad: `Updated the database file.`
- Bad: `Feat: Added new search feature`
