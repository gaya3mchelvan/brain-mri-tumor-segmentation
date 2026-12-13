"""
Apache Spark distributed processing module for Brain MRI Datasets.
Provides Spark session initialization, environment diagnostics, and distributed preprocessing.
Does NOT fabricate distributed execution metrics when Spark is unconfigured.
"""

import os
import sys
import shutil
import subprocess
from typing import Dict, Any, Optional, Tuple, List


def check_java_installed() -> Tuple[bool, Optional[str]]:
    """Checks whether Java Runtime Environment (JRE/JDK) is available via JAVA_HOME or PATH."""
    candidates = []
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        exe_name = "java.exe" if sys.platform.startswith("win") else "java"
        home_java = os.path.join(java_home, "bin", exe_name)
        if os.path.exists(home_java):
            candidates.append(home_java)

    path_java = shutil.which("java")
    if path_java and path_java not in candidates:
        candidates.append(path_java)
    if not candidates:
        candidates.append("java")

    for java_cmd in candidates:
        try:
            result = subprocess.run(
                [java_cmd, "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5
            )
            combined = (result.stderr or "") + "\n" + (result.stdout or "")
            if result.returncode == 0 or "version" in combined.lower():
                version_line = combined.strip().splitlines()[0] if combined.strip() else "Java detected"
                return True, version_line
        except Exception:
            continue
    return False, None


def get_spark_environment_status() -> Dict[str, Any]:
    """
    Inspects whether Apache Spark, PySpark, and Java dependencies are properly installed and configured.
    """
    java_ok, java_ver = check_java_installed()
    java_home = os.environ.get("JAVA_HOME")
    hadoop_home = os.environ.get("HADOOP_HOME")

    status = {
        "pyspark_installed": False,
        "pyspark_version": None,
        "java_installed": java_ok,
        "java_version": java_ver,
        "java_home": java_home,
        "hadoop_home": hadoop_home,
        "required_java": "64-bit JDK 17 or 21 (Spark 4.x) / JDK 8, 11, or 17 (Spark 3.x)",
        "ready": False,
        "message": ""
    }

    try:
        import pyspark
        status["pyspark_installed"] = True
        status["pyspark_version"] = pyspark.__version__
        major_ver = int(str(pyspark.__version__).split(".")[0])
        if major_ver >= 4:
            status["required_java"] = "64-bit JDK 17 or JDK 21 (required by PySpark 4.x)"
        else:
            status["required_java"] = "64-bit JDK 8, 11, or 17 (required by PySpark 3.x)"
    except ImportError:
        status["message"] = (
            "PySpark is not installed in the current Python environment.\n"
            "Install using: pip install pyspark"
        )
        return status
    except Exception:
        status["pyspark_installed"] = True

    if not java_ok:
        status["message"] = (
            f"Java Runtime ({status['required_java']}) was not detected via JAVA_HOME or PATH.\n"
            "Install a 64-bit JDK, set JAVA_HOME to the JDK root folder, and add %JAVA_HOME%\\bin to PATH."
        )
        return status

    status["ready"] = True
    status["message"] = f"Apache Spark {status['pyspark_version']} ready with {java_ver}."
    return status


def create_spark_session(app_name: str = "Brain_MRI_Distributed_Processing"):
    """
    Creates or retrieves a local Apache Spark session.
    Returns (spark_session, error_message).
    """
    env_status = get_spark_environment_status()
    if not env_status["ready"]:
        return None, env_status["message"]

    try:
        # Ensure Spark workers use the active Python interpreter rather than broken Windows Store aliases
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

        from pyspark.sql import SparkSession
        spark = SparkSession.builder \
            .appName(app_name) \
            .master("local[*]") \
            .config("spark.driver.memory", "2g") \
            .getOrCreate()
        return spark, None
    except Exception as e:
        return None, f"Failed to initialize Spark session: {str(e)}"
