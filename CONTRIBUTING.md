# Contributing to MARLCellNet

Thank you for your interest in contributing to MARLCellNet! This document provides guidelines and information for contributors.

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Basic understanding of reinforcement learning and multi-agent systems

### Development Setup

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/MARLCellNet.git
   cd MARLCellNet
   ```
3. **Create a virtual environment**:
   ```bash
   python -m venv marlcellnet_env
   source marlcellnet_env/bin/activate  # On Windows: marlcellnet_env\Scripts\activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
5. **Install development dependencies**:
   ```bash
   pip install pytest black flake8 mypy pre-commit
   ```

## 🔧 Development Workflow

### Making Changes

1. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** following the coding standards below

3. **Test your changes**:
   ```bash
   pytest tests/
   ```

4. **Check code quality**:
   ```bash
   black .
   flake8 .
   mypy .
   ```

5. **Commit your changes**:
   ```bash
   git add .
   git commit -m "Add: brief description of your changes"
   ```

6. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Create a Pull Request** on GitHub

## 📝 Coding Standards

### Python Style

- Follow **PEP 8** guidelines
- Use **type hints** for function parameters and return values
- Write **comprehensive docstrings** for all functions and classes
- Use **meaningful variable names**

### Code Formatting

We use **Black** for code formatting:
```bash
black .
```

### Linting

We use **Flake8** for linting:
```bash
flake8 .
```

### Type Checking

We use **MyPy** for type checking:
```bash
mypy .
```

### Example Code Style

```python
def train_marl_agents(
    env_config: Dict[str, Any],
    algorithm_config: Dict[str, Any],
    num_iterations: int = 5
) -> Dict[str, float]:
    """
    Train multi-agent reinforcement learning agents.
    
    Args:
        env_config: Environment configuration parameters
        algorithm_config: Algorithm-specific configuration
        num_iterations: Number of training iterations
        
    Returns:
        Dictionary containing training metrics
        
    Raises:
        ValueError: If configuration parameters are invalid
    """
    # Implementation here
    pass
```

## 🧪 Testing

### Writing Tests

- Write tests for all new functionality
- Use **pytest** framework
- Aim for high test coverage
- Include both unit tests and integration tests

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=network --cov-report=html

# Run specific test file
pytest tests/test_marl_environment.py
```

### Test Structure

```
tests/
├── unit/
│   ├── test_marl_environment.py
│   ├── test_marl_wrapper.py
│   └── test_algorithm_configs.py
├── integration/
│   ├── test_training_pipeline.py
│   └── test_evaluation.py
└── fixtures/
    └── test_data.py
```

## 📚 Documentation

### Code Documentation

- Write clear docstrings for all functions and classes
- Use Google-style docstrings
- Include examples in docstrings where helpful

### README Updates

- Update README.md for significant changes
- Include installation instructions for new dependencies
- Update usage examples

### API Documentation

- Document all public APIs
- Include parameter descriptions
- Provide usage examples

## 🐛 Bug Reports

When reporting bugs, please include:

1. **Description** of the bug
2. **Steps to reproduce** the issue
3. **Expected behavior** vs actual behavior
4. **Environment details**:
   - OS and version
   - Python version
   - Package versions
5. **Error messages** and stack traces
6. **Minimal code example** that reproduces the issue

## 💡 Feature Requests

When requesting features, please include:

1. **Clear description** of the feature
2. **Use case** and motivation
3. **Proposed implementation** (if you have ideas)
4. **Potential challenges** or considerations

## 🔄 Pull Request Process

### Before Submitting

1. **Ensure tests pass**:
   ```bash
   pytest
   ```

2. **Check code quality**:
   ```bash
   black .
   flake8 .
   mypy .
   ```

3. **Update documentation** if needed

4. **Add tests** for new functionality

### Pull Request Guidelines

1. **Clear title** describing the changes
2. **Detailed description** of what was changed and why
3. **Reference related issues** using keywords like "Fixes #123"
4. **Include screenshots** for UI changes
5. **Update documentation** if needed

### Review Process

1. **Automated checks** must pass
2. **Code review** by maintainers
3. **Testing** on different environments
4. **Documentation review**

## 🏷️ Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):
- **MAJOR**: Incompatible API changes
- **MINOR**: New functionality (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Checklist

- [ ] All tests pass
- [ ] Documentation updated
- [ ] Version number updated
- [ ] CHANGELOG.md updated
- [ ] Release notes prepared

## 🤝 Community Guidelines

### Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Respect different opinions and approaches

### Communication

- Use clear and concise language
- Provide context for questions
- Be patient with responses
- Help others when you can

## 📞 Getting Help

- **GitHub Issues**: For bugs and feature requests
- **Discussions**: For questions and general discussion
- **Email**: vivek.vignesh@example.com for direct contact

## 🙏 Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to MARLCellNet! 🚀
