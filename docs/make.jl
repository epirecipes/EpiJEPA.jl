using Documenter
using EpiJEPA

# Bundle rendered Quarto vignettes into `docs/src/vignettes/` following the `Sellke.jl` pattern.
const SRC = joinpath(@__DIR__, "src")
const VIGNETTES = normpath(joinpath(@__DIR__, "..", "vignettes"))
let copied = 0
    if isdir(VIGNETTES)
        dest = joinpath(SRC, "vignettes")
        for f in sort(filter(f -> endswith(f, ".html") && occursin(r"^\d\d_", f), readdir(VIGNETTES)))
            mkpath(dest)
            cp(joinpath(VIGNETTES, f), joinpath(dest, f); force = true)
            copied += 1
        end
    end
    copied == 0 && @warn "no rendered vignettes found in $(VIGNETTES); run `quarto render` there first"
    @info "bundled $(copied) rendered vignette(s)"
end

DocMeta.setdocmeta!(EpiJEPA, :DocTestSetup, :(using EpiJEPA); recursive = true)

const HAS_GIT = isdir(joinpath(@__DIR__, "..", ".git"))

makedocs(;
    sitename = "EpiJEPA.jl",
    modules = [EpiJEPA],
    authors = "Simon D. W. Frost and contributors",
    repo = HAS_GIT ? Remotes.GitHub("epirecipes", "EpiJEPA.jl") : "",
    remotes = HAS_GIT ? Dict() : nothing,
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link = "main",
        canonical = "https://epirecip.es/EpiJEPA.jl",
        assets = String[],
        size_threshold = 600 * 1024,
        size_threshold_warn = 200 * 1024,
    ),
    pages = [
        "Home" => "index.md",
        "Guides" => [
            "Architecture & Lux.jl Design" => "guide_architecture.md",
            "Multi-Pathogen Zero-Shot Principles" => "guide_multipathogen.md",
            "Building Your Own JEPA & Custom Simulator" => "guide_custom_jepa.md",
        ],
        "Vignettes" => "vignettes.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
    warnonly = [:cross_references, :missing_docs],
    linkcheck = false,
)

deploydocs(;
    repo = "github.com/epirecipes/EpiJEPA.jl",
    devbranch = "main",
    push_preview = true,
)
