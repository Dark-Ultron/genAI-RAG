# Project Standards

## Version Control
- Main branch is protected
- Create feature branches: feature/description
- Use conventional commits: feat: add login, fix: resolve bug

## Testing
- Minimum 80% code coverage required
- Run tests before pushing: pytest
- Use pytest fixtures for reusable test data

## Documentation
- README.md required for each project
- API docs via docstrings
- Update docs when changing features

## CI/CD
- GitHub Actions for CI
- Auto-deploy to staging on main
- Production deploy requires approval

## Monitoring
- Log levels: DEBUG, INFO, WARNING, ERROR
- Use Sentry for error tracking
- Dashboards in Grafana