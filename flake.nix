{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    simwork.url = "git+ssh://git@git.novadiscovery.net/jinko/jinko.git";
  };
  outputs = { nixpkgs, self, flake-utils, simwork, ... }: flake-utils.lib.eachDefaultSystem (system:
  let
    pkgs = nixpkgs.outputs.legacyPackages.${system};
  in {
    legacyPackages.simwork = simwork;
    devShells = {
      default = pkgs.mkShell {
        buildInputs = with pkgs; [
          python313
          poetry
          gcc
          openssl
          libz
          ruff
          google-cloud-sdk # gcloud, for `gws auth setup`.
        ];
        shellHook = ''
          export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.libz}/lib
          python -m venv .venv-full
          source .venv-full/bin/activate
          export POETRY_VIRTUALENVS_IN_PROJECT=true
          export POETRY_VIRTUALENVS_PATH=".venv-full"
          poetry sync --only main,test,dev --extras "full"
        '';
      };
      slim = pkgs.mkShell {
        buildInputs = with pkgs; [
          python313
          poetry
          gcc
          openssl
          libz
          ruff
        ];
        shellHook = ''
          export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.libz}/lib
          python -m venv .venv-slim
          source .venv-slim/bin/activate
          export POETRY_VIRTUALENVS_IN_PROJECT=true
          export POETRY_VIRTUALENVS_PATH=".venv-slim"
          poetry sync --only main,test_slim
        '';
      };
    };
  });
}
