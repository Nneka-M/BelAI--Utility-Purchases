from playwright.sync_api import sync_playwright
import json
import re

def extract_volume(text):
    match = re.search(r'(\d+(\.\d+)?GB)', text.upper())
    return match.group(1) if match else "unknown"

def normalize_duration(tab_text):
    return tab_text.lower().replace("-", "").replace(" ", "")

def normalize_network(network_value):
    return network_value.lower()

def scrape_data():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        page.goto("https://www.belpower.ng/dashboard/electricity")

        input("Login and wait for dashboard, then press ENTER...")

        page.wait_for_selector("select[aria-label='Select Network']")

        results = []

        # Get all network options
        network_options = page.query_selector_all(
            "select[aria-label='Distribution Com'] option"
        )

        for option in network_options:
            network_value = option.get_attribute("value")
            network = normalize_network(network_value)

            print(f"\n--- Switching to {network.upper()} ---")

            # Select network
            page.select_option("select[aria-label='Select Network']", network_value)

            page.wait_for_timeout(1500)

            # Now handle tabs
            tabs = page.query_selector_all(".tabs button")

            for tab in tabs:
                try:
                    tab_name = tab.inner_text().strip()
                    duration = normalize_duration(tab_name)

                    print(f"Scraping {network} - {tab_name}")

                    tab.click()
                    page.wait_for_timeout(1500)

                    page.wait_for_selector(".bundle_options button")

                    bundles = page.query_selector_all(".bundle_options button")

                    for btn in bundles:
                        try:
                            name = btn.query_selector("span").inner_text().strip()
                            price_text = btn.query_selector("p").inner_text().strip()

                            price = int(
                                price_text.replace("₦", "")
                                .replace(",", "")
                                .replace(".00", "")
                            )

                            volume = extract_volume(name)

                            item = {
                                "id": f"{network}_{volume.lower()}_{duration}",
                                "name": name,
                                "metadata": {
                                    "type": "option",
                                    "price": price,
                                    "option_group": f"data_bundle_{network}_{duration}",
                                    "volume_of_data": volume,
                                    "intent": "buy_data",
                                    "name": name
                                }
                            }

                            results.append(item)

                        except Exception as e:
                            print("Error parsing bundle:", e)

                except Exception as e:
                    print("Error with tab:", e)

        browser.close()
        return results

def scrape_discos():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        page.goto("https://www.belpower.ng/dashboard/electricity")

        input("Login and wait for dashboard, then press ENTER...")

        page.wait_for_selector("select[aria-label='Distribution Company']")

        disco_elements = page.query_selector_all("select[aria-label='Distribution Company'] option")
        discos = [elem.inner_text().strip() for elem in disco_elements if elem.get_attribute("value")]

        results= []
        for item in discos:
            item = {
                                "id": f"item_{item.lower()}",
                                "name": item,
                                "metadata": {
                                    "type": "option",
                                    "option_group": "electricity_disco_list",
                                    "intent": "buy_electricity",
                                    "category": "disco",
                                    "name": item
                                }
                            }
            results.append(item)
        
        browser.close()
        return results
    
def tv_subscription_list():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        page.goto("https://www.belpower.ng/dashboard/cable")

        input("Login and wait for dashboard, then press ENTER...")

        page.wait_for_selector("select[aria-label='Select Provider'] ")
        results = []
        tv_options = page.query_selector_all("select[aria-label='Select Provider'] option")

        for option in tv_options:
            provider_value = option.get_attribute("value")
            provider = normalize_network(provider_value)

            print(f"\n--- Switching to {provider.upper()} ---")
            
            if provider != 'gotv':
                page.select_option("select[aria-label='Select Provider']", provider_value)
                page.wait_for_timeout(1500)
                tabs = page.query_selector_all(".tabs button")

                for tab in tabs:
                    try:
                        tab_name = tab.inner_text().strip()
                        print(f"Scraping {provider} - {tab_name}")

                        tab.click()
                        page.wait_for_timeout(1500)

                        page.wait_for_selector(".bundle_options button")

                        bundles = page.query_selector_all(".bundle_options button")

                        for btn in bundles:
                            try:
                                name = btn.query_selector("span").inner_text().strip()
                                price_text = btn.query_selector("p").inner_text().strip()

                                price = int(
                                    price_text.replace("₦", "")
                                    .replace(",", "")
                                    .replace(".00", "")
                                )

                                item = {
                                    "id": f"{provider}_{name.lower().replace(' ', '_')}",
                                    "name": name,
                                    "metadata": {
                                        "type": "option",
                                        "price": price,
                                        "option_group": f"tv_{provider}",
                                        "intent": "buy_cable",
                                        "name": name
                                    }
                                }

                                results.append(item)

                            except Exception as e:
                                print("Error parsing bundle:", e)

                    except Exception as e:
                        print("Error with tab:", e)

            else:
        
            # Select provider
                page.select_option("select[aria-label='Select Provider']", provider_value)

                page.wait_for_timeout(1500)

                page.wait_for_selector(".non_dstv_packages button")

                packages = page.query_selector_all(".non_dstv_packages button")

            
                for btn in packages:
                        ps = btn.query_selector_all("p")
                        name = ps[0].inner_text().strip()
                        price_text = ps[1].inner_text().strip()

                        price = int(
                                    price_text.replace("₦", "")
                                    .replace(",", "")
                                    .replace(".00", "")
                                )

                        item = {
                                    "id": f"{provider}_{name.lower().replace(' ', '_')}",
                                    "name": name,
                                    "metadata": {
                                        "type": "option",
                                        "price": price,
                                        "option_group": f"tv_{provider}",
                                        "intent": "buy_cable",
                                        "name": name
                                    }
                                }

                        results.append(item)

        
        browser.close()
        return results

if __name__ == "__main__":
    
    data = tv_subscription_list()

    with open("tv_plans.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print("✅ Data saved to tv_plans.json")