#!/usr/bin/env python3
"""Prepare the bundled 331 MB Qwen3-0.6B MLX 4-bit model folder and generate SpinorOptMem.xcodeproj
with Swift Package dependencies (`mlx-swift`, `mlx-swift-lm`, `swift-transformers`) for 100% on-device iOS inference."""
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "SpinorOptMem"
PROJ_DIR = APP_DIR / "SpinorOptMem.xcodeproj"
PROJ_DIR.mkdir(parents=True, exist_ok=True)

HUGINN_MODEL_DIR = Path("/Users/mathew/Development/llg-spinor-lm/spinor_huginn_export/output/qwen3-0.6b-huginn-4bit")
FALLBACK_MODEL_DIR = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router/mlx_model_4bit")
SRC_MODEL_DIR = HUGINN_MODEL_DIR if (HUGINN_MODEL_DIR / "huginn_graft.safetensors").exists() else FALLBACK_MODEL_DIR
DST_MODEL_DIR = APP_DIR / "Models" / "qwen3-0.6b-tool-4bit"

TEAM_ID = "88X59PVX4X"
BUNDLE_ID = "app.spinor.optmem"

CORE_FILES = [
    "Core/KeychainStore.swift",
    "Core/OptMemStore.swift",
    "Core/SessionStore.swift",
    "Core/MCPClient.swift",
    "Core/ToolPolicy.swift",
    "Core/ToolRegistry.swift",
    "Core/AudioRecorder.swift",
    "Core/SpeechRecognizer.swift",
    "Core/SpinorQwen3HuginnModel.swift",
    "Core/OnDeviceMLXEngine.swift",
    "Core/AgentEngine.swift",
    "Core/SpinorLoopGraft.swift",
]
UI_FILES = [
    "UI/SpinorOptMemApp.swift",
    "UI/ContentView.swift",
    "UI/ChatView.swift",
    "UI/OptMemView.swift",
    "UI/SettingsView.swift",
]
SWIFT_FILES = CORE_FILES + UI_FILES


def prepare_bundled_model():
    """Hardlink model weights (0 extra bytes on APFS) and embed chat_template in tokenizer_config.json."""
    if not SRC_MODEL_DIR.exists():
        raise FileNotFoundError(f"Source MLX model not found: {SRC_MODEL_DIR}")
    DST_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name in [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
        "chat_template.jinja",
        "huginn_graft.safetensors",
    ]:
        src = SRC_MODEL_DIR / name
        dst = DST_MODEL_DIR / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if not src.exists():
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    # Embed chat_template inside tokenizer_config.json so swift-transformers loads it reliably
    tok_cfg = json.loads((SRC_MODEL_DIR / "tokenizer_config.json").read_text())
    tok_cfg["chat_template"] = (SRC_MODEL_DIR / "chat_template.jinja").read_text()
    (DST_MODEL_DIR / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n")
    print(f"Prepared bundled model at {DST_MODEL_DIR}")


def uid(tag: str) -> str:
    return hashlib.md5(f"spinoroptmem:{tag}".encode()).hexdigest()[:24].upper()


prepare_bundled_model()

# Fixed IDs
PROJ_ID = uid("project")
MAIN_GROUP_ID = uid("group:main")
CORE_GROUP_ID = uid("group:core")
UI_GROUP_ID = uid("group:ui")
RES_GROUP_ID = uid("group:resources")
MODELS_GROUP_ID = uid("group:models")
PROD_GROUP_ID = uid("group:products")
APP_PROD_ID = uid("product:SpinorOptMem.app")
TARGET_ID = uid("target:SpinorOptMem")
SOURCES_PHASE_ID = uid("phase:sources")
FRAMEWORKS_PHASE_ID = uid("phase:frameworks")
RESOURCES_PHASE_ID = uid("phase:resources")
PROJ_CFG_LIST_ID = uid("cfglist:project")
PROJ_DBG_ID = uid("cfg:project:debug")
PROJ_REL_ID = uid("cfg:project:release")
TGT_CFG_LIST_ID = uid("cfglist:target")
TGT_DBG_ID = uid("cfg:target:debug")
TGT_REL_ID = uid("cfg:target:release")
INFO_PLIST_REF_ID = uid("fileref:Resources/Info.plist")
LOCAL_SECRETS_REF_ID = uid("fileref:Resources/LocalSecrets.plist")
LOCAL_SECRETS_BUILD_ID = uid("buildfile:Resources/LocalSecrets.plist")
HAS_LOCAL_SECRETS = (APP_DIR / "Resources" / "LocalSecrets.plist").exists()
MODEL_FOLDER_REF_ID = uid("fileref:Models/qwen3-0.6b-tool-4bit")
MODEL_FOLDER_BUILD_ID = uid("buildfile:Models/qwen3-0.6b-tool-4bit")

# Swift Package References
PKG_MLX_SWIFT_ID = uid("pkg:mlx-swift")
PKG_MLX_LM_ID = uid("pkg:mlx-swift-lm")
PKG_TRANSFORMERS_ID = uid("pkg:swift-transformers")

# Swift Package Products
PROD_SPECS = [
    ("MLX", PKG_MLX_SWIFT_ID),
    ("MLXNN", PKG_MLX_SWIFT_ID),
    ("MLXLLM", PKG_MLX_LM_ID),
    ("MLXLMCommon", PKG_MLX_LM_ID),
    ("Tokenizers", PKG_TRANSFORMERS_ID),
]

file_refs = []
build_files = []
source_build_ids = []
framework_build_ids = []
pkg_prod_entries = []
pkg_prod_dep_ids = []
core_ref_ids = []
ui_ref_ids = []

for rel in SWIFT_FILES:
    name = Path(rel).name
    fref = uid(f"fileref:{rel}")
    bfile = uid(f"buildfile:{rel}")
    file_refs.append(
        f'\t\t{fref} /* {name} */ = {{isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = {name}; sourceTree = "<group>"; }};'
    )
    build_files.append(
        f'\t\t{bfile} /* {name} in Sources */ = {{isa = PBXBuildFile; fileRef = {fref} /* {name} */; }};'
    )
    source_build_ids.append(f"\t\t\t\t{bfile} /* {name} in Sources */,")
    if rel.startswith("Core/"):
        core_ref_ids.append(f"\t\t\t\t{fref} /* {name} */,")
    else:
        ui_ref_ids.append(f"\t\t\t\t{fref} /* {name} */,")

for prod_name, pkg_id in PROD_SPECS:
    dep_id = uid(f"pkgdep:{prod_name}")
    bfile_id = uid(f"buildfile:pkg:{prod_name}")
    pkg_prod_dep_ids.append(f"\t\t\t\t{dep_id} /* {prod_name} */,")
    pkg_prod_entries.append(
        f"""\t\t{dep_id} /* {prod_name} */ = {{
\t\t\tisa = XCSwiftPackageProductDependency;
\t\t\tpackage = {pkg_id};
\t\t\tproductName = {prod_name};
\t\t}};"""
    )
    build_files.append(
        f'\t\t{bfile_id} /* {prod_name} in Frameworks */ = {{isa = PBXBuildFile; productRef = {dep_id} /* {prod_name} */; }};'
    )
    framework_build_ids.append(f"\t\t\t\t{bfile_id} /* {prod_name} in Frameworks */,")

build_files.append(
    f'\t\t{MODEL_FOLDER_BUILD_ID} /* qwen3-0.6b-tool-4bit in Resources */ = {{isa = PBXBuildFile; fileRef = {MODEL_FOLDER_REF_ID} /* qwen3-0.6b-tool-4bit */; }};'
)
if HAS_LOCAL_SECRETS:
    build_files.append(
        f'\t\t{LOCAL_SECRETS_BUILD_ID} /* LocalSecrets.plist in Resources */ = {{isa = PBXBuildFile; fileRef = {LOCAL_SECRETS_REF_ID} /* LocalSecrets.plist */; }};'
    )

file_refs.append(
    f'\t\t{INFO_PLIST_REF_ID} /* Info.plist */ = {{isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; }};'
)
if HAS_LOCAL_SECRETS:
    file_refs.append(
        f'\t\t{LOCAL_SECRETS_REF_ID} /* LocalSecrets.plist */ = {{isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = LocalSecrets.plist; sourceTree = "<group>"; }};'
    )
file_refs.append(
    f'\t\t{MODEL_FOLDER_REF_ID} /* qwen3-0.6b-tool-4bit */ = {{isa = PBXFileReference; lastKnownFileType = folder; path = "qwen3-0.6b-tool-4bit"; sourceTree = "<group>"; }};'
)
file_refs.append(
    f'\t\t{APP_PROD_ID} /* SpinorOptMem.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = SpinorOptMem.app; sourceTree = BUILT_PRODUCTS_DIR; }};'
)

secrets_group_line = (
    f"\t\t\t\t{LOCAL_SECRETS_REF_ID} /* LocalSecrets.plist */,\n" if HAS_LOCAL_SECRETS else ""
)
secrets_phase_line = (
    f"\t\t\t\t{LOCAL_SECRETS_BUILD_ID} /* LocalSecrets.plist in Resources */,\n" if HAS_LOCAL_SECRETS else ""
)

pbxproj = f"""// !$*UTF8*$!
{{
\tarchiveVersion = 1;
\tclasses = {{
\t}};
\tobjectVersion = 56;
\tobjects = {{

/* Begin PBXBuildFile section */
{chr(10).join(build_files)}
/* End PBXBuildFile section */

/* Begin PBXFileReference section */
{chr(10).join(file_refs)}
/* End PBXFileReference section */

/* Begin PBXFrameworksBuildPhase section */
\t\t{FRAMEWORKS_PHASE_ID} /* Frameworks */ = {{
\t\t\tisa = PBXFrameworksBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{chr(10).join(framework_build_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXFrameworksBuildPhase section */

/* Begin PBXGroup section */
\t\t{MAIN_GROUP_ID} = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t\t{CORE_GROUP_ID} /* Core */,
\t\t\t\t{UI_GROUP_ID} /* UI */,
\t\t\t\t{RES_GROUP_ID} /* Resources */,
\t\t\t\t{MODELS_GROUP_ID} /* Models */,
\t\t\t\t{PROD_GROUP_ID} /* Products */,
\t\t\t);
\t\t\tsourceTree = "<group>";
\t\t}};
\t\t{CORE_GROUP_ID} /* Core */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
{chr(10).join(core_ref_ids)}
\t\t\t);
\t\t\tpath = Core;
\t\t\tsourceTree = "<group>";
\t\t}};
\t\t{UI_GROUP_ID} /* UI */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
{chr(10).join(ui_ref_ids)}
\t\t\t);
\t\t\tpath = UI;
\t\t\tsourceTree = "<group>";
\t\t}};
\t\t{RES_GROUP_ID} /* Resources */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t\t{INFO_PLIST_REF_ID} /* Info.plist */,
{secrets_group_line}\t\t\t);
\t\t\tpath = Resources;
\t\t\tsourceTree = "<group>";
\t\t}};
\t\t{MODELS_GROUP_ID} /* Models */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t\t{MODEL_FOLDER_REF_ID} /* qwen3-0.6b-tool-4bit */,
\t\t\t);
\t\t\tpath = Models;
\t\t\tsourceTree = "<group>";
\t\t}};
\t\t{PROD_GROUP_ID} /* Products */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t\t{APP_PROD_ID} /* SpinorOptMem.app */,
\t\t\t);
\t\t\tname = Products;
\t\t\tsourceTree = "<group>";
\t\t}};
/* End PBXGroup section */

/* Begin PBXNativeTarget section */
\t\t{TARGET_ID} /* SpinorOptMem */ = {{
\t\t\tisa = PBXNativeTarget;
\t\t\tbuildConfigurationList = {TGT_CFG_LIST_ID} /* Build configuration list for PBXNativeTarget "SpinorOptMem" */;
\t\t\tbuildPhases = (
\t\t\t\t{SOURCES_PHASE_ID} /* Sources */,
\t\t\t\t{FRAMEWORKS_PHASE_ID} /* Frameworks */,
\t\t\t\t{RESOURCES_PHASE_ID} /* Resources */,
\t\t\t);
\t\t\tbuildRules = (
\t\t\t);
\t\t\tdependencies = (
\t\t\t);
\t\t\tname = SpinorOptMem;
\t\t\tpackageProductDependencies = (
{chr(10).join(pkg_prod_dep_ids)}
\t\t\t);
\t\t\tproductName = SpinorOptMem;
\t\t\tproductReference = {APP_PROD_ID} /* SpinorOptMem.app */;
\t\t\tproductType = "com.apple.product-type.application";
\t\t}};
/* End PBXNativeTarget section */

/* Begin PBXProject section */
\t\t{PROJ_ID} /* Project object */ = {{
\t\t\tisa = PBXProject;
\t\t\tattributes = {{
\t\t\t\tBuildIndependentTargetsInParallel = 1;
\t\t\t\tLastSwiftUpdateCheck = 1600;
\t\t\t\tLastUpgradeCheck = 1600;
\t\t\t\tTargetAttributes = {{
\t\t\t\t\t{TARGET_ID} = {{
\t\t\t\t\t\tCreatedOnToolsVersion = 16.0;
\t\t\t\t\t\tDevelopmentTeam = {TEAM_ID};
\t\t\t\t\t\tProvisioningStyle = Automatic;
\t\t\t\t\t}};
\t\t\t\t}};
\t\t\t}};
\t\t\tbuildConfigurationList = {PROJ_CFG_LIST_ID} /* Build configuration list for PBXProject "SpinorOptMem" */;
\t\t\tcompatibilityVersion = "Xcode 14.0";
\t\t\tdevelopmentRegion = en;
\t\t\thasScannedForEncodings = 0;
\t\t\tknownRegions = (
\t\t\t\ten,
\t\t\t\tBase,
\t\t\t);
\t\t\tmainGroup = {MAIN_GROUP_ID};
\t\t\tpackageReferences = (
\t\t\t\t{PKG_MLX_SWIFT_ID} /* XCRemoteSwiftPackageReference "mlx-swift" */,
\t\t\t\t{PKG_MLX_LM_ID} /* XCRemoteSwiftPackageReference "mlx-swift-lm" */,
\t\t\t\t{PKG_TRANSFORMERS_ID} /* XCRemoteSwiftPackageReference "swift-transformers" */,
\t\t\t);
\t\t\tproductRefGroup = {PROD_GROUP_ID} /* Products */;
\t\t\tprojectDirPath = "";
\t\t\tprojectRoot = "";
\t\t\ttargets = (
\t\t\t\t{TARGET_ID} /* SpinorOptMem */,
\t\t\t);
\t\t}};
/* End PBXProject section */

/* Begin PBXResourcesBuildPhase section */
\t\t{RESOURCES_PHASE_ID} /* Resources */ = {{
\t\t\tisa = PBXResourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
\t\t\t\t{MODEL_FOLDER_BUILD_ID} /* qwen3-0.6b-tool-4bit in Resources */,
{secrets_phase_line}\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXResourcesBuildPhase section */

/* Begin PBXSourcesBuildPhase section */
\t\t{SOURCES_PHASE_ID} /* Sources */ = {{
\t\t\tisa = PBXSourcesBuildPhase;
\t\t\tbuildActionMask = 2147483647;
\t\t\tfiles = (
{chr(10).join(source_build_ids)}
\t\t\t);
\t\t\trunOnlyForDeploymentPostprocessing = 0;
\t\t}};
/* End PBXSourcesBuildPhase section */

/* Begin XCBuildConfiguration section */
\t\t{PROJ_DBG_ID} /* Debug */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tALWAYS_SEARCH_USER_PATHS = NO;
\t\t\t\tCLANG_ENABLE_MODULES = YES;
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tDEVELOPMENT_TEAM = {TEAM_ID};
\t\t\t\tENABLE_TESTABILITY = YES;
\t\t\t\tIPHONEOS_DEPLOYMENT_TARGET = 17.0;
\t\t\t\tMTL_ENABLE_DEBUG_INFO = INCLUDE_SOURCE;
\t\t\t\tONLY_ACTIVE_ARCH = YES;
\t\t\t\tSDKROOT = iphoneos;
\t\t\t\tSWIFT_ACTIVE_COMPILATION_CONDITIONS = "DEBUG $(inherited)";
\t\t\t\tSWIFT_OPTIMIZATION_LEVEL = "-Onone";
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t}};
\t\t\tname = Debug;
\t\t}};
\t\t{PROJ_REL_ID} /* Release */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tALWAYS_SEARCH_USER_PATHS = NO;
\t\t\t\tCLANG_ENABLE_MODULES = YES;
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tDEVELOPMENT_TEAM = {TEAM_ID};
\t\t\t\tIPHONEOS_DEPLOYMENT_TARGET = 17.0;
\t\t\t\tSDKROOT = iphoneos;
\t\t\t\tSWIFT_COMPILATION_MODE = wholemodule;
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t}};
\t\t\tname = Release;
\t\t}};
\t\t{TGT_DBG_ID} /* Debug */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 4;
\t\t\t\tDEVELOPMENT_TEAM = {TEAM_ID};
\t\t\t\tGENERATE_INFOPLIST_FILE = NO;
\t\t\t\tINFOPLIST_FILE = Resources/Info.plist;
\t\t\t\tLD_RUNPATH_SEARCH_PATHS = (
\t\t\t\t\t"$(inherited)",
\t\t\t\t\t"@executable_path/Frameworks",
\t\t\t\t);
\t\t\t\tMARKETING_VERSION = 0.4.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = {BUNDLE_ID};
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tSUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
\t\t\t\tSUPPORTS_MACCATALYST = NO;
\t\t\t\tSWIFT_EMIT_LOC_STRINGS = YES;
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t}};
\t\t\tname = Debug;
\t\t}};
\t\t{TGT_REL_ID} /* Release */ = {{
\t\t\tisa = XCBuildConfiguration;
\t\t\tbuildSettings = {{
\t\t\t\tCODE_SIGN_STYLE = Automatic;
\t\t\t\tCURRENT_PROJECT_VERSION = 4;
\t\t\t\tDEVELOPMENT_TEAM = {TEAM_ID};
\t\t\t\tGENERATE_INFOPLIST_FILE = NO;
\t\t\t\tINFOPLIST_FILE = Resources/Info.plist;
\t\t\t\tLD_RUNPATH_SEARCH_PATHS = (
\t\t\t\t\t"$(inherited)",
\t\t\t\t\t"@executable_path/Frameworks",
\t\t\t\t);
\t\t\t\tMARKETING_VERSION = 0.4.0;
\t\t\t\tPRODUCT_BUNDLE_IDENTIFIER = {BUNDLE_ID};
\t\t\t\tPRODUCT_NAME = "$(TARGET_NAME)";
\t\t\t\tSUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
\t\t\t\tSUPPORTS_MACCATALYST = NO;
\t\t\t\tSWIFT_EMIT_LOC_STRINGS = YES;
\t\t\t\tSWIFT_VERSION = 5.0;
\t\t\t\tTARGETED_DEVICE_FAMILY = "1,2";
\t\t\t}};
\t\t\tname = Release;
\t\t}};
/* End XCBuildConfiguration section */

/* Begin XCConfigurationList section */
\t\t{PROJ_CFG_LIST_ID} /* Build configuration list for PBXProject "SpinorOptMem" */ = {{
\t\t\tisa = XCConfigurationList;
\t\t\tbuildConfigurations = (
\t\t\t\t{PROJ_DBG_ID} /* Debug */,
\t\t\t\t{PROJ_REL_ID} /* Release */,
\t\t\t);
\t\t\tdefaultConfigurationIsVisible = 0;
\t\t\tdefaultConfigurationName = Release;
\t\t}};
\t\t{TGT_CFG_LIST_ID} /* Build configuration list for PBXNativeTarget "SpinorOptMem" */ = {{
\t\t\tisa = XCConfigurationList;
\t\t\tbuildConfigurations = (
\t\t\t\t{TGT_DBG_ID} /* Debug */,
\t\t\t\t{TGT_REL_ID} /* Release */,
\t\t\t);
\t\t\tdefaultConfigurationIsVisible = 0;
\t\t\tdefaultConfigurationName = Release;
\t\t}};
/* End XCConfigurationList section */

/* Begin XCRemoteSwiftPackageReference section */
\t\t{PKG_MLX_SWIFT_ID} /* XCRemoteSwiftPackageReference "mlx-swift" */ = {{
\t\t\tisa = XCRemoteSwiftPackageReference;
\t\t\trepositoryURL = "https://github.com/ml-explore/mlx-swift";
\t\t\trequirement = {{
\t\t\t\tkind = upToNextMinorVersion;
\t\t\t\tminimumVersion = 0.33.0;
\t\t\t}};
\t\t}};
\t\t{PKG_MLX_LM_ID} /* XCRemoteSwiftPackageReference "mlx-swift-lm" */ = {{
\t\t\tisa = XCRemoteSwiftPackageReference;
\t\t\trepositoryURL = "https://github.com/ml-explore/mlx-swift-lm";
\t\t\trequirement = {{
\t\t\t\tkind = upToNextMinorVersion;
\t\t\t\tminimumVersion = 3.33.0;
\t\t\t}};
\t\t}};
\t\t{PKG_TRANSFORMERS_ID} /* XCRemoteSwiftPackageReference "swift-transformers" */ = {{
\t\t\tisa = XCRemoteSwiftPackageReference;
\t\t\trepositoryURL = "https://github.com/huggingface/swift-transformers";
\t\t\trequirement = {{
\t\t\t\tkind = upToNextMajorVersion;
\t\t\t\tminimumVersion = 1.3.0;
\t\t\t}};
\t\t}};
/* End XCRemoteSwiftPackageReference section */

/* Begin XCSwiftPackageProductDependency section */
{chr(10).join(pkg_prod_entries)}
/* End XCSwiftPackageProductDependency section */
\t}};
\trootObject = {PROJ_ID} /* Project object */;
}}
"""

(PROJ_DIR / "project.pbxproj").write_text(pbxproj)
print(f"Generated {PROJ_DIR / 'project.pbxproj'}")
