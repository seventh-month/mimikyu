#!/bin/sh
# Builds share-catcher.apk with the SDK pieces in tools/android (see README note in build output).
set -e
cd "$(dirname "$0")"
BT=../../tools/android/android-14
JAR=../../tools/android/android-34/android.jar
rm -rf build && mkdir -p build/classes
"$BT/aapt2.exe" link --manifest AndroidManifest.xml -I "$JAR" --min-sdk-version 24 --target-sdk-version 34 -o build/base.apk
javac -nowarn -source 8 -target 8 -bootclasspath "$JAR" -d build/classes src/com/basebot/sharecatcher/*.java 2>&1 | grep -v "^warning" || true
cmd //c "$(cygpath -w $BT/d8.bat)" --lib "$(cygpath -w $JAR)" --output "$(cygpath -w build)" $(find build/classes -name '*.class' -exec cygpath -w {} \;)
(cd build && jar uf base.apk classes.dex)
"$BT/zipalign.exe" -f 4 build/base.apk build/aligned.apk
[ -f debug.keystore ] || keytool -genkeypair -keystore debug.keystore -storepass android -keypass android \
    -alias basebot -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=base_bot" >/dev/null 2>&1
cmd //c "$(cygpath -w $BT/apksigner.bat)" sign --ks debug.keystore --ks-pass pass:android --out share-catcher.apk build/aligned.apk
echo built share-catcher.apk
